"""
MLX Multi-Head Training Backend for Haze.

Implements a Multi-Head MLP architecture for simultaneous:
  - Direction prediction (3-class classification: bearish/neutral/bullish)
  - Return prediction (regression: expected return)

Architecture:
    Input (80 dims) → Shared Backbone → ┬→ Direction Head → Softmax(3)
                                         └→ Return Head → Linear(1)

The model supports multi-asset learning (BTC/ETH/SOL) with cross-asset features
and hybrid scaling strategies.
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
        "MLX backend is required for multi-head training. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e

if TYPE_CHECKING:
    from haze.models.training.dataset import SupervisedDataset


@dataclass(frozen=True)
class MultiHeadMlpConfig:
    """
    Configuration for Multi-Head MLP model.

    Architecture parameters:
        shared_hidden_sizes: Hidden layer sizes for shared backbone
        direction_hidden_sizes: Hidden layer sizes for direction head
        return_hidden_sizes: Hidden layer sizes for return head
        dropout: Dropout rate for shared layers
        head_dropout: Dropout rate for task-specific heads

    Training parameters:
        epochs: Maximum training epochs
        batch_size: Mini-batch size
        learning_rate: Adam optimizer learning rate
        weight_decay: L2 regularization weight
        patience: Early stopping patience (epochs)
        seed: Random seed for reproducibility

    Data split:
        train_frac: Training set fraction (0.7 = 70%)
        val_frac: Validation set fraction (0.15 = 15%)

    Loss weights:
        direction_loss_weight: Weight for direction classification loss
        return_loss_weight: Weight for return regression loss
    """

    # Architecture
    shared_hidden_sizes: list[int] = (128, 64, 32)
    direction_hidden_sizes: list[int] = (16,)
    return_hidden_sizes: list[int] = (16,)
    dropout: float = 0.2
    head_dropout: float = 0.1

    # Training
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 7
    train_frac: float = 0.7
    val_frac: float = 0.15
    patience: int = 5

    # Loss weights
    direction_loss_weight: float = 1.0
    return_loss_weight: float = 1.0


@dataclass(frozen=True)
class MultiHeadModelMetadata:
    """
    Metadata for trained Multi-Head MLP model.

    Stores all information needed for model deployment and inference:
    - Architecture config
    - Feature/label specs
    - Scaler parameters
    - Training metrics
    """

    created_at: str
    model_type: str
    task: str  # "multihead"
    input_dim: int

    # Architecture
    shared_hidden_sizes: list[int]
    direction_hidden_sizes: list[int]
    return_hidden_sizes: list[int]
    dropout: float
    head_dropout: float

    # Features & Labels
    feature_names: list[str]
    direction_label: str
    return_label: str
    direction_threshold: float
    horizon_candles: int
    pairs: list[str]
    timeframe: str

    # Scaler
    scaler_mean: list[float]
    scaler_std: list[float]

    # Dataset split
    train_size: int
    val_size: int
    test_size: int

    # Metrics
    metrics: dict[str, dict[str, float]]  # {"direction": {...}, "return": {...}}


class MultiHeadMlp(nn.Module):
    """
    Multi-Head MLP with shared backbone and task-specific heads.

    Forward pass returns:
        (direction_logits, return_pred)
        - direction_logits: (batch, 3) unnormalized scores
        - return_pred: (batch,) scalar predictions
    """

    def __init__(
        self,
        input_dim: int,
        shared_hidden_sizes: list[int],
        direction_hidden_sizes: list[int],
        return_hidden_sizes: list[int],
        dropout: float,
        head_dropout: float,
    ):
        super().__init__()

        # Shared Backbone
        self.shared_layers = self._build_backbone(
            input_dim, list(shared_hidden_sizes), dropout
        )

        # Direction Head (Classification: 3 classes)
        self.direction_head = self._build_direction_head(
            shared_hidden_sizes[-1], list(direction_hidden_sizes), head_dropout
        )

        # Return Head (Regression: 1 output)
        self.return_head = self._build_return_head(
            shared_hidden_sizes[-1], list(return_hidden_sizes), head_dropout
        )

    def _build_backbone(
        self, input_dim: int, hidden_sizes: list[int], dropout: float
    ) -> nn.Sequential:
        """Build shared feature extraction backbone."""
        layers: list[nn.Module] = []
        current_dim = input_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        return nn.Sequential(*layers)

    def _build_direction_head(
        self, input_dim: int, hidden_sizes: list[int], dropout: float
    ) -> nn.Sequential:
        """Build direction classification head (output: 3 classes)."""
        layers: list[nn.Module] = []
        current_dim = input_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        # Final output layer: 3 classes (bearish=0, neutral=1, bullish=2)
        layers.append(nn.Linear(current_dim, 3))

        return nn.Sequential(*layers)

    def _build_return_head(
        self, input_dim: int, hidden_sizes: list[int], dropout: float
    ) -> nn.Sequential:
        """Build return regression head (output: 1 scalar)."""
        layers: list[nn.Module] = []
        current_dim = input_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        # Final output layer: 1 scalar (expected return)
        layers.append(nn.Linear(current_dim, 1))

        return nn.Sequential(*layers)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """
        Forward pass.

        Args:
            x: Input features (batch, input_dim)

        Returns:
            (direction_logits, return_pred)
            - direction_logits: (batch, 3) unnormalized scores
            - return_pred: (batch,) scalar predictions
        """
        # Shared feature extraction
        shared_features = self.shared_layers(x)

        # Task-specific heads
        direction_logits = self.direction_head(shared_features)  # (batch, 3)
        return_pred = self.return_head(shared_features).squeeze(-1)  # (batch,)

        return direction_logits, return_pred


def _split_indices_by_pair(
    dataset,  # SupervisedDataset with y_direction and y_return
    *,
    train_frac: float,
    val_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset indices by pair (time-series split per asset).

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

    row_pairs = dataset.row_pairs
    for pair in dataset.pairs:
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


def _joint_loss(
    model: MultiHeadMlp,
    X: mx.array,
    y_direction: mx.array,
    y_return: mx.array,
    *,
    direction_weight: float,
    return_weight: float,
) -> mx.array:
    """
    Compute joint multi-task loss.

    Loss = w1 * CrossEntropy(direction) + w2 * MSE(return)

    Args:
        model: MultiHeadMlp instance
        X: Input features (batch, input_dim)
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


def _evaluate_multihead(
    model: MultiHeadMlp,
    X: np.ndarray,
    y_direction: np.ndarray,
    y_return: np.ndarray,
) -> dict[str, float]:
    """
    Evaluate multi-head model on a dataset.

    Returns:
        {
            "direction_loss": float,
            "direction_acc": float,
            "return_loss": float (MAE),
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


def train_multihead_mlp(
    dataset,  # SupervisedDataset with y_direction and y_return
    *,
    config: MultiHeadMlpConfig,
    output_dir: Path,
) -> MultiHeadModelMetadata:
    """
    Train a Multi-Head MLP model for direction + return prediction.

    Args:
        dataset: SupervisedDataset with .y_direction (int64) and .y_return (float32)
        config: Training configuration
        output_dir: Directory to save weights.npz and metadata.json

    Returns:
        Trained model metadata
    """
    # Split data
    train_idx, val_idx, test_idx = _split_indices_by_pair(
        dataset, train_frac=config.train_frac, val_frac=config.val_frac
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

    # Standardize features using HybridScaler (for multi-asset learning)
    # Uses global scaling for cross-asset features and per-asset scaling for coin-specific features
    from haze.models.training.scalers import HybridScaler

    scaler = HybridScaler(feature_names=dataset.feature_names)
    asset_indices_train = dataset.row_pairs[train_idx]
    asset_indices_val = dataset.row_pairs[val_idx]

    X_train = scaler.fit_transform(X_train, asset_indices=asset_indices_train)
    X_val = scaler.transform(X_val, asset_indices=asset_indices_val)

    if X_test is not None:
        asset_indices_test = dataset.row_pairs[test_idx]
        X_test = scaler.transform(X_test, asset_indices=asset_indices_test)

    # Initialize model
    mx.random.seed(config.seed)

    model = MultiHeadMlp(
        input_dim=X_train.shape[1],
        shared_hidden_sizes=list(config.shared_hidden_sizes),
        direction_hidden_sizes=list(config.direction_hidden_sizes),
        return_hidden_sizes=list(config.return_hidden_sizes),
        dropout=float(config.dropout),
        head_dropout=float(config.head_dropout),
    )

    optimizer = optim.AdamW(
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    # Loss and gradient function
    loss_and_grad = nn.value_and_grad(
        model,
        lambda m, X, y_dir, y_ret: _joint_loss(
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

    for epoch in range(int(config.epochs)):
        # Shuffle training data
        perm = rng.permutation(X_train.shape[0])
        train_batches = _batches(perm, config.batch_size)

        for batch_perm in train_batches:
            Xb = mx.array(X_train[batch_perm])
            yb_dir = mx.array(y_direction_train[batch_perm])
            yb_ret = mx.array(y_return_train[batch_perm])

            loss, grads = loss_and_grad(model, Xb, yb_dir, yb_ret)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

        # Validation evaluation
        val_metrics = _evaluate_multihead(model, X_val, y_direction_val, y_return_val)
        val_loss = val_metrics["direction_loss"] + val_metrics["return_mae"]

        # Early stopping
        if val_loss + 1e-9 < best_val_loss:
            best_val_loss = val_loss
            best_params = dict(mlx_utils.tree_flatten(model.parameters()))
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= int(config.patience):
            break

    # Restore best model
    if best_params is not None:
        nested = mlx_utils.tree_unflatten(best_params)
        model.update(nested)
        mx.eval(model.parameters())

    # Final evaluation
    train_metrics = _evaluate_multihead(
        model, X_train, y_direction_train, y_return_train
    )
    val_metrics = _evaluate_multihead(model, X_val, y_direction_val, y_return_val)

    test_metrics = {}
    if (
        X_test is not None
        and y_direction_test is not None
        and y_return_test is not None
    ):
        test_metrics = _evaluate_multihead(model, X_test, y_direction_test, y_return_test)

    # Prepare metadata
    metadata = MultiHeadModelMetadata(
        created_at=datetime.now(UTC).isoformat(),
        model_type="mlx_multihead_mlp",
        task="multihead",
        input_dim=int(X_train.shape[1]),
        shared_hidden_sizes=list(config.shared_hidden_sizes),
        direction_hidden_sizes=list(config.direction_hidden_sizes),
        return_hidden_sizes=list(config.return_hidden_sizes),
        dropout=float(config.dropout),
        head_dropout=float(config.head_dropout),
        feature_names=list(dataset.feature_names),
        direction_label=dataset.direction_label,
        return_label=dataset.return_label,
        direction_threshold=dataset.direction_threshold,
        horizon_candles=int(dataset.horizon_candles),
        pairs=list(dataset.pairs),
        timeframe=dataset.timeframe,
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
    _save_multihead_artifact(
        output_dir=output_dir, model=model, metadata=metadata, scaler=scaler
    )

    return metadata


def _save_multihead_artifact(
    *,
    output_dir: Path,
    model: MultiHeadMlp,
    metadata: MultiHeadModelMetadata,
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


def load_multihead_artifact(
    output_dir: Path,
) -> tuple[MultiHeadMlp, MultiHeadModelMetadata]:
    """Load multi-head model and metadata from disk."""
    meta_path = output_dir / "metadata.json"
    weights_path = output_dir / "weights.npz"

    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing multi-head artifact files in: {output_dir}")

    metadata_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = MultiHeadModelMetadata(**metadata_dict)

    model = MultiHeadMlp(
        input_dim=metadata.input_dim,
        shared_hidden_sizes=list(metadata.shared_hidden_sizes),
        direction_hidden_sizes=list(metadata.direction_hidden_sizes),
        return_hidden_sizes=list(metadata.return_hidden_sizes),
        dropout=float(metadata.dropout),
        head_dropout=float(metadata.head_dropout),
    )

    loaded = mx.load(str(weights_path))
    nested = mlx_utils.tree_unflatten(loaded)
    model.update(nested)
    mx.eval(model.parameters())

    return model, metadata


__all__ = [
    "MultiHeadMlpConfig",
    "MultiHeadModelMetadata",
    "MultiHeadMlp",
    "train_multihead_mlp",
    "load_multihead_artifact",
]
