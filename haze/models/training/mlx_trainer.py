"""
MLX training backend for Haze.

Implements a small MLP for:
  - regression: future_return_*
  - classification: future_direction_*

The model is trained purely on locally cached data and pySFG-derived features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TYPE_CHECKING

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
        "MLX backend is required for local training. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e

if TYPE_CHECKING:
    from haze.models.training.dataset import SupervisedDataset


TaskType = Literal["regression", "classification"]


@dataclass(frozen=True)
class StandardScaler:
    mean_: np.ndarray
    std_: np.ndarray

    @staticmethod
    def fit(X: np.ndarray) -> "StandardScaler":
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std = np.where(std == 0, 1.0, std)
        return StandardScaler(mean_=mean.astype(np.float32), std_=std.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)


@dataclass(frozen=True)
class MlxMlpConfig:
    hidden_sizes: list[int] = (64, 32)
    dropout: float = 0.0
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 7
    train_frac: float = 0.7
    val_frac: float = 0.15
    patience: int = 5


@dataclass(frozen=True)
class MlxModelMetadata:
    created_at: str
    model_type: str
    task: TaskType
    input_dim: int
    hidden_sizes: list[int]
    dropout: float
    feature_names: list[str]
    label_name: str
    timeframe: str
    horizon_candles: int
    pairs: list[str]
    scaler_mean: list[float]
    scaler_std: list[float]
    train_size: int
    val_size: int
    test_size: int
    metrics: dict[str, float]
    direction_threshold: float | None = None


class Mlp(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.net = nn.Sequential(*layers)

    def __call__(self, x: mx.array) -> mx.array:
        return self.net(x).squeeze(-1)


def _infer_task(label_name: str) -> TaskType:
    if label_name.startswith("future_direction"):
        return "classification"
    if label_name.startswith("future_return"):
        return "regression"
    raise ValueError(f"Unsupported label for task inference: {label_name}")


def _split_indices_by_pair(
    dataset: SupervisedDataset, *, train_frac: float, val_frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    return [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]


def _mse_loss(model: nn.Module, X: mx.array, y: mx.array) -> mx.array:
    pred = model(X)
    return mx.mean((pred - y) ** 2)


def _bce_loss(model: nn.Module, X: mx.array, y: mx.array) -> mx.array:
    logits = model(X)
    probs = mx.sigmoid(logits)
    eps = 1e-7
    return -mx.mean(y * mx.log(probs + eps) + (1.0 - y) * mx.log(1.0 - probs + eps))


def _evaluate_regression(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    pred = model(mx.array(X)).astype(mx.float32)
    loss = mx.mean((pred - mx.array(y)) ** 2)
    return float(loss.item())


def _evaluate_classification(model: nn.Module, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    logits = model(mx.array(X)).astype(mx.float32)
    probs = mx.sigmoid(logits)
    eps = 1e-7
    loss = -mx.mean(mx.array(y) * mx.log(probs + eps) + (1.0 - mx.array(y)) * mx.log(1.0 - probs + eps))
    preds = (probs >= 0.5).astype(mx.float32)
    acc = mx.mean((preds == mx.array(y)).astype(mx.float32))
    return float(loss.item()), float(acc.item())


def save_mlx_artifact(
    *,
    output_dir: Path,
    model: nn.Module,
    metadata: MlxModelMetadata,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "weights.npz"
    meta_path = output_dir / "metadata.json"

    flat_params = dict(mlx_utils.tree_flatten(model.parameters()))
    mx.savez(str(weights_path), **flat_params)

    meta_path.write_text(json.dumps(asdict(metadata), indent=2, sort_keys=True), encoding="utf-8")


def load_mlx_artifact(output_dir: Path) -> tuple[nn.Module, MlxModelMetadata]:
    meta_path = output_dir / "metadata.json"
    weights_path = output_dir / "weights.npz"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing MLX artifact files in: {output_dir}")

    metadata_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = MlxModelMetadata(**metadata_dict)

    model = Mlp(
        input_dim=metadata.input_dim,
        hidden_sizes=list(metadata.hidden_sizes),
        dropout=float(metadata.dropout),
    )
    loaded = mx.load(str(weights_path))
    nested = mlx_utils.tree_unflatten(loaded)
    model.update(nested)
    mx.eval(model.parameters())
    return model, metadata


def scaler_from_metadata(metadata: MlxModelMetadata) -> StandardScaler:
    mean = np.asarray(metadata.scaler_mean, dtype=np.float32)
    std = np.asarray(metadata.scaler_std, dtype=np.float32)
    return StandardScaler(mean_=mean, std_=std)


def predict_mlx_mlp(
    model: nn.Module,
    metadata: MlxModelMetadata,
    X: np.ndarray,
) -> np.ndarray:
    if X.size == 0:
        return np.asarray([], dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != metadata.input_dim:
        raise ValueError(
            f"Input feature dimension mismatch: {X.shape[1]} != {metadata.input_dim}"
        )

    scaler = scaler_from_metadata(metadata)
    X_scaled = scaler.transform(X)
    preds = model(mx.array(X_scaled)).astype(mx.float32)
    if metadata.task == "classification":
        preds = mx.sigmoid(preds)
    mx.eval(preds)
    return np.asarray(preds)


def train_mlx_mlp(
    dataset: SupervisedDataset,
    *,
    config: MlxMlpConfig,
    output_dir: Path,
) -> MlxModelMetadata:
    task = _infer_task(dataset.label_name)

    train_idx, val_idx, test_idx = _split_indices_by_pair(
        dataset, train_frac=config.train_frac, val_frac=config.val_frac
    )
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Not enough data to create train/val splits.")

    X_train = dataset.X[train_idx]
    y_train = dataset.y[train_idx]
    X_val = dataset.X[val_idx]
    y_val = dataset.y[val_idx]
    X_test = dataset.X[test_idx] if test_idx.size else None
    y_test = dataset.y[test_idx] if test_idx.size else None

    scaler = StandardScaler.fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    if X_test is not None:
        X_test = scaler.transform(X_test)

    mx.random.seed(config.seed)

    model = Mlp(
        input_dim=X_train.shape[1], hidden_sizes=list(config.hidden_sizes), dropout=float(config.dropout)
    )
    optimizer = optim.AdamW(
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    if task == "regression":
        loss_fn = _mse_loss
    else:
        loss_fn = _bce_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    best_val = float("inf")
    best_params: dict | None = None
    bad_epochs = 0

    rng = np.random.default_rng(config.seed)
    for epoch in range(int(config.epochs)):
        perm = rng.permutation(X_train.shape[0])
        train_batches = _batches(perm, config.batch_size)

        for batch_perm in train_batches:
            Xb = mx.array(X_train[batch_perm])
            yb = mx.array(y_train[batch_perm])

            loss, grads = loss_and_grad(model, Xb, yb)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

        if task == "regression":
            val_loss = _evaluate_regression(model, X_val, y_val)
        else:
            val_loss, val_acc = _evaluate_classification(model, X_val, y_val)

        if val_loss + 1e-9 < best_val:
            best_val = val_loss
            best_params = dict(mlx_utils.tree_flatten(model.parameters()))
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= int(config.patience):
            break

    if best_params is not None:
        nested = mlx_utils.tree_unflatten(best_params)
        model.update(nested)
        mx.eval(model.parameters())

    metrics: dict[str, float] = {"best_val_loss": float(best_val)}
    if task == "regression":
        metrics["train_mse"] = _evaluate_regression(model, X_train, y_train)
        if X_test is not None and y_test is not None and X_test.size:
            metrics["test_mse"] = _evaluate_regression(model, X_test, y_test)
    else:
        train_loss, train_acc = _evaluate_classification(model, X_train, y_train)
        metrics["train_loss"] = train_loss
        metrics["train_acc"] = train_acc
        if X_test is not None and y_test is not None and X_test.size:
            test_loss, test_acc = _evaluate_classification(model, X_test, y_test)
            metrics["test_loss"] = test_loss
            metrics["test_acc"] = test_acc

    metadata = MlxModelMetadata(
        created_at=datetime.now(UTC).isoformat(),
        model_type="mlx_mlp",
        task=task,
        input_dim=int(X_train.shape[1]),
        hidden_sizes=list(config.hidden_sizes),
        dropout=float(config.dropout),
        feature_names=list(dataset.feature_names),
        label_name=dataset.label_name,
        timeframe=dataset.timeframe,
        horizon_candles=int(dataset.horizon_candles),
        pairs=list(dataset.pairs),
        scaler_mean=scaler.mean_.astype(float).tolist(),
        scaler_std=scaler.std_.astype(float).tolist(),
        train_size=int(train_idx.size),
        val_size=int(val_idx.size),
        test_size=int(test_idx.size),
        metrics=metrics,
        direction_threshold=dataset.direction_threshold,
    )

    save_mlx_artifact(output_dir=output_dir, model=model, metadata=metadata)
    return metadata


__all__ = [
    "MlxMlpConfig",
    "MlxModelMetadata",
    "StandardScaler",
    "load_mlx_artifact",
    "predict_mlx_mlp",
    "scaler_from_metadata",
    "save_mlx_artifact",
    "train_mlx_mlp",
]
