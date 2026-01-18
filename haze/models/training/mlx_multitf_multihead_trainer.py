"""
MLX Multi-Timeframe Multi-Head Training Backend for Haze.

Implements training pipeline for multi-timeframe multi-task learning:
  - Handles 3D input: (n_samples, n_timeframes, n_features)
  - Dual labels: direction (3-class) + return (regression)
  - Time-series split by trading pair
  - Early stopping with patience
  - HybridScaler for multi-asset learning

Author: Haze Trading System
Date: 2026-01-18
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import json
import math

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils as mlx_utils
except Exception as e:  # pragma: no cover
    raise ImportError(
        "MLX backend is required for multi-timeframe training. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e

from haze.models.training.mlx_multitf_multihead_model import (
    MultiTFMultiHeadConfig,
    MultiTFMultiHeadMLP,
)

if TYPE_CHECKING:
    from haze.models.training.dataset import MultiHeadDataset


@dataclass(frozen=True)
class MultiTFModelMetadata:
    """
    Metadata for trained Multi-Timeframe Multi-Head model.

    Stores all information needed for model deployment and inference:
    - Architecture config
    - Feature/label specs
    - Scaler parameters
    - Training metrics
    """

    created_at: str
    model_type: str  # "mlx_multitf_multihead_mlp"
    task: str  # "multitf_multihead"

    # Architecture
    n_timeframes: int
    n_features: int
    attention_heads: int
    attention_dim: int
    shared_hidden_sizes: list[int]
    direction_hidden_sizes: list[int]
    return_hidden_sizes: list[int]
    shared_dropout: float
    head_dropout: float
    use_attention: bool

    # Features & Labels
    feature_names: list[str]
    timeframes: list[str]
    direction_label: str
    return_label: str
    direction_threshold: float
    horizon_candles: int
    pairs: list[str]
    base_timeframe: str

    # Scaler
    scaler_mean: list[float]
    scaler_std: list[float]

    # Dataset split
    train_size: int
    val_size: int
    test_size: int

    # Metrics
    metrics: dict[str, dict[str, float]]  # {"direction": {...}, "return": {...}}


def _split_3d_indices_by_pair(
    X: np.ndarray,  # (n_samples, n_timeframes, n_features)
    row_pairs: np.ndarray,
    pairs: list[str],
    *,
    train_frac: float,
    val_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split 3D dataset indices by pair (time-series split per asset).

    Args:
        X: 3D feature array (n_samples, n_timeframes, n_features)
        row_pairs: Array of pair names for each sample
        pairs: List of unique pairs
        train_frac: Training set fraction
        val_frac: Validation set fraction

    Returns:
        (train_idx, val_idx, test_idx) as numpy arrays
    """
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1).")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1.0.")

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for pair in pairs:
        pair_indices = np.flatnonzero(row_pairs == pair)
        if pair_indices.size == 0:
            continue

        n = int(pair_indices.size)
        train_end = int(math.floor(n * train_frac))
        val_end = int(math.floor(n * (train_frac + val_frac)))

        train_idx.extend(pair_indices[:train_end].tolist())
        val_idx.extend(pair_indices[train_end:val_end].tolist())
        test_idx.extend(pair_indices[val_end:].tolist())

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


def _batches(indices: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Generate batch index arrays."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    return [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]


def _joint_loss_3d(
    model: MultiTFMultiHeadMLP,
    X: mx.array,  # (batch, n_timeframes, n_features)
    y_direction: mx.array,  # (batch,)
    y_return: mx.array,  # (batch,)
    *,
    direction_weight: float,
    return_weight: float,
) -> mx.array:
    """
    Compute joint multi-task loss for 3D input.

    Loss = w1 * CrossEntropy(direction) + w2 * MSE(return)

    Args:
        model: MultiTFMultiHeadMLP instance
        X: Input features (batch, n_timeframes, n_features)
        y_direction: Direction labels (batch,) as int64 [0, 1, 2]
        y_return: Return targets (batch,) as float32
        direction_weight: Weight for direction loss
        return_weight: Weight for return loss

    Returns:
        Weighted sum of losses
    """
    direction_logits, return_pred = model(X)

    # Direction Loss: Cross-Entropy (3-class classification)
    direction_loss = mx.mean(nn.losses.cross_entropy(direction_logits, y_direction))

    # Return Loss: MSE (regression)
    return_loss = mx.mean((return_pred - y_return) ** 2)

    # Weighted sum
    total_loss = direction_weight * direction_loss + return_weight * return_loss

    return total_loss


def _evaluate_multitf_multihead(
    model: MultiTFMultiHeadMLP,
    X: np.ndarray,  # (n_samples, n_timeframes, n_features)
    y_direction: np.ndarray,
    y_return: np.ndarray,
) -> dict[str, float]:
    """
    Evaluate multi-timeframe multi-head model on a dataset.

    Returns:
        {
            "direction_loss": float,
            "direction_acc": float,
            "return_mae": float,
        }
    """
    direction_logits, return_pred = model(mx.array(X))

    # Direction metrics
    direction_loss = mx.mean(
        nn.losses.cross_entropy(direction_logits, mx.array(y_direction))
    )
    direction_preds = mx.argmax(direction_logits, axis=1)
    direction_acc = mx.mean(
        (direction_preds == mx.array(y_direction)).astype(mx.float32)
    )

    # Return metrics (use MAE for interpretability)
    return_mae = mx.mean(mx.abs(return_pred - mx.array(y_return)))

    return {
        "direction_loss": float(direction_loss.item()),
        "direction_acc": float(direction_acc.item()),
        "return_mae": float(return_mae.item()),
    }


def train_multitf_multihead_mlp(
    dataset,  # MultiHeadDataset with X: (n_samples, n_timeframes, n_features)
    timeframes: list[str],
    *,
    config: MultiTFMultiHeadConfig,
    output_dir: Path,
) -> MultiTFModelMetadata:
    """
    Train a Multi-Timeframe Multi-Head MLP model.

    Args:
        dataset: MultiHeadDataset with:
            - X: (n_samples, n_timeframes, n_features) 3D array
            - y_direction: (n_samples,) int64 labels [0, 1, 2]
            - y_return: (n_samples,) float32 returns
            - row_pairs: (n_samples,) pair strings
            - Other metadata
        timeframes: List of timeframe strings (e.g., ['1m', '5m', '1h', ...])
        config: Training configuration
        output_dir: Directory to save weights.npz and metadata.json

    Returns:
        Trained model metadata
    """
    # Validate input shapes
    if dataset.X.ndim != 3:
        raise ValueError(f"Expected 3D input X, got shape: {dataset.X.shape}")

    n_samples, n_timeframes, n_features = dataset.X.shape

    if n_timeframes != config.n_timeframes:
        raise ValueError(
            f"Config expects {config.n_timeframes} timeframes, "
            f"but dataset has {n_timeframes}"
        )
    if n_features != config.n_features:
        raise ValueError(
            f"Config expects {config.n_features} features, "
            f"but dataset has {n_features}"
        )

    # Split data by pair (time-series split)
    train_idx, val_idx, test_idx = _split_3d_indices_by_pair(
        dataset.X,
        dataset.row_pairs,
        dataset.pairs,
        train_frac=config.train_frac,
        val_frac=config.val_frac,
    )

    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Not enough data to create train/val splits.")

    X_train = dataset.X[train_idx]
    y_direction_train = dataset.y_direction[train_idx]
    y_return_train = dataset.y_return[train_idx]

    X_val = dataset.X[val_idx]
    y_direction_val = dataset.y_direction[val_idx]
    y_return_val = dataset.y_return[val_idx]

    X_test = dataset.X[test_idx] if test_idx.size else None
    y_direction_test = dataset.y_direction[test_idx] if test_idx.size else None
    y_return_test = dataset.y_return[test_idx] if test_idx.size else None

    # Standardize features using HybridScaler
    # For 3D data: apply scaler per-timeframe, per-feature
    from haze.models.training.scalers import HybridScaler

    # Reshape to 2D for scaler fitting: (n_samples * n_timeframes, n_features)
    X_train_2d = X_train.reshape(-1, n_features)
    asset_indices_train = np.repeat(dataset.row_pairs[train_idx], n_timeframes)

    scaler = HybridScaler(feature_names=dataset.feature_names)
    X_train_2d_scaled = scaler.fit_transform(X_train_2d, asset_indices=asset_indices_train)

    # Reshape back to 3D
    X_train = X_train_2d_scaled.reshape(-1, n_timeframes, n_features)

    # Transform validation set
    X_val_2d = X_val.reshape(-1, n_features)
    asset_indices_val = np.repeat(dataset.row_pairs[val_idx], n_timeframes)
    X_val_2d_scaled = scaler.transform(X_val_2d, asset_indices=asset_indices_val)
    X_val = X_val_2d_scaled.reshape(-1, n_timeframes, n_features)

    # Transform test set
    if X_test is not None:
        X_test_2d = X_test.reshape(-1, n_features)
        asset_indices_test = np.repeat(dataset.row_pairs[test_idx], n_timeframes)
        X_test_2d_scaled = scaler.transform(X_test_2d, asset_indices=asset_indices_test)
        X_test = X_test_2d_scaled.reshape(-1, n_timeframes, n_features)

    # Initialize model
    mx.random.seed(config.seed)

    model = MultiTFMultiHeadMLP(
        n_timeframes=int(config.n_timeframes),
        n_features=int(config.n_features),
        attention_heads=int(config.attention_heads),
        attention_dim=int(config.attention_dim),
        shared_hidden_sizes=list(config.shared_hidden_sizes),
        direction_hidden_sizes=list(config.direction_hidden_sizes),
        return_hidden_sizes=list(config.return_hidden_sizes),
        shared_dropout=float(config.shared_dropout),
        head_dropout=float(config.head_dropout),
        use_attention=bool(config.use_attention),
    )

    optimizer = optim.AdamW(
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    # Loss and gradient function
    loss_and_grad = nn.value_and_grad(
        model,
        lambda m, X, y_dir, y_ret: _joint_loss_3d(
            m,
            X,
            y_dir,
            y_ret,
            direction_weight=config.direction_loss_weight,
            return_weight=config.return_loss_weight,
        ),
    )

    # Training loop with early stopping
    best_val_loss = float("inf")
    best_params: dict | None = None
    bad_epochs = 0

    rng = np.random.default_rng(config.seed)

    print(f"\n{'='*80}")
    print(f"Training Multi-Timeframe Multi-Head MLP")
    print(f"{'='*80}")
    print(f"  Input shape: ({n_samples}, {n_timeframes}, {n_features})")
    print(f"  Train samples: {X_train.shape[0]:,}")
    print(f"  Val samples: {X_val.shape[0]:,}")
    print(f"  Timeframes: {timeframes}")
    print(f"  Features per TF: {n_features}")
    print(f"  Attention heads: {config.attention_heads}")
    print(f"  Epochs: {config.epochs} (patience={config.patience})")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"{'='*80}\n")

    for epoch in range(int(config.epochs)):
        # Shuffle training data
        perm = rng.permutation(X_train.shape[0])
        train_batches = _batches(perm, config.batch_size)

        epoch_loss = 0.0
        for batch_perm in train_batches:
            Xb = mx.array(X_train[batch_perm])
            yb_dir = mx.array(y_direction_train[batch_perm])
            yb_ret = mx.array(y_return_train[batch_perm])

            loss, grads = loss_and_grad(model, Xb, yb_dir, yb_ret)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            epoch_loss += float(loss.item())

        avg_train_loss = epoch_loss / len(train_batches)

        # Validation evaluation
        val_metrics = _evaluate_multitf_multihead(model, X_val, y_direction_val, y_return_val)
        val_loss = val_metrics["direction_loss"] + val_metrics["return_mae"]

        # Print progress
        print(
            f"Epoch {epoch+1:3d}/{config.epochs}: "
            f"train_loss={avg_train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_dir_acc={val_metrics['direction_acc']:.2%}, "
            f"val_ret_mae={val_metrics['return_mae']:.4f}"
        )

        # Early stopping
        if val_loss + 1e-9 < best_val_loss:
            best_val_loss = val_loss
            best_params = dict(mlx_utils.tree_flatten(model.parameters()))
            bad_epochs = 0
            print(f"  ✓ New best model! (val_loss={val_loss:.4f})")
        else:
            bad_epochs += 1

        if bad_epochs >= int(config.patience):
            print(f"\nEarly stopping triggered (patience={config.patience})")
            break

    # Restore best model
    if best_params is not None:
        nested = mlx_utils.tree_unflatten(best_params)
        model.update(nested)
        mx.eval(model.parameters())

    # Final evaluation
    print(f"\n{'='*80}")
    print("Final Evaluation")
    print(f"{'='*80}")

    train_metrics = _evaluate_multitf_multihead(
        model, X_train, y_direction_train, y_return_train
    )
    val_metrics = _evaluate_multitf_multihead(model, X_val, y_direction_val, y_return_val)

    print(f"  Train - Direction Acc: {train_metrics['direction_acc']:.2%}, Return MAE: {train_metrics['return_mae']:.4f}")
    print(f"  Val   - Direction Acc: {val_metrics['direction_acc']:.2%}, Return MAE: {val_metrics['return_mae']:.4f}")

    test_metrics = {}
    if (
        X_test is not None
        and y_direction_test is not None
        and y_return_test is not None
    ):
        test_metrics = _evaluate_multitf_multihead(model, X_test, y_direction_test, y_return_test)
        print(f"  Test  - Direction Acc: {test_metrics['direction_acc']:.2%}, Return MAE: {test_metrics['return_mae']:.4f}")

    print(f"{'='*80}\n")

    # Prepare metadata
    metadata = MultiTFModelMetadata(
        created_at=datetime.now(UTC).isoformat(),
        model_type="mlx_multitf_multihead_mlp",
        task="multitf_multihead",
        n_timeframes=int(n_timeframes),
        n_features=int(n_features),
        attention_heads=int(config.attention_heads),
        attention_dim=int(config.attention_dim),
        shared_hidden_sizes=list(config.shared_hidden_sizes),
        direction_hidden_sizes=list(config.direction_hidden_sizes),
        return_hidden_sizes=list(config.return_hidden_sizes),
        shared_dropout=float(config.shared_dropout),
        head_dropout=float(config.head_dropout),
        use_attention=bool(config.use_attention),
        feature_names=list(dataset.feature_names),
        timeframes=list(timeframes),
        direction_label=dataset.direction_label,
        return_label=dataset.return_label,
        direction_threshold=dataset.direction_threshold,
        horizon_candles=int(dataset.horizon_candles),
        pairs=list(dataset.pairs),
        base_timeframe=dataset.timeframe,
        scaler_mean=scaler.mean_.astype(float).tolist(),
        scaler_std=scaler.std_.astype(float).tolist(),
        train_size=int(train_idx.size),
        val_size=int(val_idx.size),
        test_size=int(test_idx.size),
        metrics={
            "direction": {
                "train_loss": train_metrics["direction_loss"],
                "train_acc": train_metrics["direction_acc"],
                "val_loss": val_metrics["direction_loss"],
                "val_acc": val_metrics["direction_acc"],
                **({
                    "test_loss": test_metrics["direction_loss"],
                    "test_acc": test_metrics["direction_acc"],
                } if test_metrics else {}),
            },
            "return": {
                "train_mae": train_metrics["return_mae"],
                "val_mae": val_metrics["return_mae"],
                **({
                    "test_mae": test_metrics["return_mae"],
                } if test_metrics else {}),
            },
        },
    )

    # Save artifacts
    _save_multitf_artifact(
        output_dir=output_dir, model=model, metadata=metadata, scaler=scaler
    )

    return metadata


def _save_multitf_artifact(
    *,
    output_dir: Path,
    model: MultiTFMultiHeadMLP,
    metadata: MultiTFModelMetadata,
    scaler,  # HybridScaler
) -> None:
    """Save model weights, metadata, and scaler to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "weights.npz"
    meta_path = output_dir / "metadata.json"

    flat_params = dict(mlx_utils.tree_flatten(model.parameters()))
    mx.savez(str(weights_path), **flat_params)

    meta_path.write_text(
        json.dumps(asdict(metadata), indent=2, sort_keys=True), encoding="utf-8"
    )

    # Save HybridScaler for inference
    scaler.save(output_dir)

    print(f"\n✓ Model saved to: {output_dir}")
    print(f"  - weights.npz")
    print(f"  - metadata.json")
    print(f"  - scaler files\n")


def load_multitf_artifact(
    output_dir: Path,
) -> tuple[MultiTFMultiHeadMLP, MultiTFModelMetadata]:
    """Load multi-timeframe multi-head model and metadata from disk."""
    meta_path = output_dir / "metadata.json"
    weights_path = output_dir / "weights.npz"

    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing model artifact files in: {output_dir}")

    metadata_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = MultiTFModelMetadata(**metadata_dict)

    model = MultiTFMultiHeadMLP(
        n_timeframes=metadata.n_timeframes,
        n_features=metadata.n_features,
        attention_heads=metadata.attention_heads,
        attention_dim=metadata.attention_dim,
        shared_hidden_sizes=list(metadata.shared_hidden_sizes),
        direction_hidden_sizes=list(metadata.direction_hidden_sizes),
        return_hidden_sizes=list(metadata.return_hidden_sizes),
        shared_dropout=float(metadata.shared_dropout),
        head_dropout=float(metadata.head_dropout),
        use_attention=bool(metadata.use_attention),
    )

    loaded = mx.load(str(weights_path))
    nested = mlx_utils.tree_unflatten(loaded)
    model.update(nested)
    mx.eval(model.parameters())

    return model, metadata


__all__ = [
    "MultiTFModelMetadata",
    "train_multitf_multihead_mlp",
    "load_multitf_artifact",
]
