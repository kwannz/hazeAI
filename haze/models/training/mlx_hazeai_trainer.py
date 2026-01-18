"""
MLX multi-horizon trainer for HazeAI.

Trains a single MLX MLP that outputs direction (3-class) and return
for multiple horizons using multi-timeframe pySFG features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import json
import math

import numpy as np
import pandas as pd

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils as mlx_utils
except Exception as e:  # pragma: no cover
    raise ImportError(
        "MLX backend is required for HazeAI training. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e

from haze.models.training.scalers import HybridScaler

if TYPE_CHECKING:
    from haze.models.training.dataset import HazeAIDataset


@dataclass(frozen=True)
class HazeAIMlxConfig:
    timeframes: list[str]
    horizons: list[str]
    feature_names: list[str]
    hidden_sizes: list[int] = (256, 128, 64)
    dropout: float = 0.2
    head_dropout: float = 0.1
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 7
    train_frac: float = 0.7
    val_frac: float = 0.15
    patience: int = 5
    direction_loss_weight: float = 0.6
    return_loss_weight: float = 0.4


@dataclass(frozen=True)
class HazeAIMlxMetadata:
    created_at: str
    model_type: str
    task: str
    input_dim: int
    hidden_sizes: list[int]
    dropout: float
    head_dropout: float
    n_timeframes: int
    n_features: int
    n_horizons: int
    timeframes: list[str]
    horizons: list[str]
    feature_names: list[str]
    horizon_candles: list[int]
    pairs: list[str]
    timeframe: str
    direction_threshold: float
    train_size: int
    val_size: int
    test_size: int
    metrics: dict[str, dict[str, float]]


class HazeAIMultiHorizonMlp(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_horizons: int,
        hidden_sizes: list[int],
        dropout: float,
        head_dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)

        dir_layers: list[nn.Module] = []
        if head_dropout > 0:
            dir_layers.append(nn.Dropout(head_dropout))
        dir_layers.append(nn.Linear(current_dim, n_horizons * 3))
        self.direction_head = nn.Sequential(*dir_layers)

        ret_layers: list[nn.Module] = []
        if head_dropout > 0:
            ret_layers.append(nn.Dropout(head_dropout))
        ret_layers.append(nn.Linear(current_dim, n_horizons))
        self.return_head = nn.Sequential(*ret_layers)

        self.n_horizons = n_horizons

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        shared = self.backbone(x)
        direction_logits = self.direction_head(shared).reshape(-1, self.n_horizons, 3)
        return_pred = self.return_head(shared).reshape(-1, self.n_horizons)
        return direction_logits, return_pred


def _split_indices_by_pair(
    dataset: HazeAIDataset, *, train_frac: float, val_frac: float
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


def _joint_loss(
    model: HazeAIMultiHorizonMlp,
    X: mx.array,
    y_dir: mx.array,
    y_ret: mx.array,
    *,
    direction_weight: float,
    return_weight: float,
) -> mx.array:
    dir_logits, ret_pred = model(X)
    dir_logits = dir_logits.reshape(-1, 3)
    y_dir_flat = y_dir.reshape(-1)
    dir_loss = mx.mean(nn.losses.cross_entropy(dir_logits, y_dir_flat))
    ret_loss = mx.mean(mx.abs(ret_pred - y_ret))
    return direction_weight * dir_loss + return_weight * ret_loss


def _evaluate_hazeai(
    model: HazeAIMultiHorizonMlp,
    X: np.ndarray,
    y_dir: np.ndarray,
    y_ret: np.ndarray,
) -> dict[str, float]:
    dir_logits, ret_pred = model(mx.array(X))
    dir_preds = mx.argmax(dir_logits, axis=-1)
    dir_acc = mx.mean((dir_preds == mx.array(y_dir)).astype(mx.float32))
    ret_mae = mx.mean(mx.abs(ret_pred - mx.array(y_ret)))
    return {
        "direction_acc": float(dir_acc.item()),
        "return_mae": float(ret_mae.item()),
        "direction_loss": float(
            mx.mean(nn.losses.cross_entropy(dir_logits.reshape(-1, 3), mx.array(y_dir).reshape(-1))).item()
        ),
    }


def train_hazeai_mlx(
    dataset: HazeAIDataset,
    *,
    config: HazeAIMlxConfig,
    output_dir: Path,
) -> HazeAIMlxMetadata:
    train_idx, val_idx, test_idx = _split_indices_by_pair(
        dataset, train_frac=config.train_frac, val_frac=config.val_frac
    )
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Not enough data to create train/val splits.")

    X = dataset.X.reshape(dataset.X.shape[0], -1)
    feature_names_flat = [
        f"tf_{tf}_{feature}" for tf in dataset.timeframes for feature in dataset.feature_names
    ]

    X_train = X[train_idx]
    y_dir_train = dataset.y_direction[train_idx]
    y_ret_train = dataset.y_return[train_idx]

    X_val = X[val_idx]
    y_dir_val = dataset.y_direction[val_idx]
    y_ret_val = dataset.y_return[val_idx]

    X_test = X[test_idx] if test_idx.size else None
    y_dir_test = dataset.y_direction[test_idx] if test_idx.size else None
    y_ret_test = dataset.y_return[test_idx] if test_idx.size else None

    scaler = HybridScaler(feature_names=feature_names_flat)
    asset_indices_train = dataset.row_pairs[train_idx]
    asset_indices_val = dataset.row_pairs[val_idx]

    X_train = scaler.fit_transform(X_train, asset_indices=asset_indices_train)
    X_val = scaler.transform(X_val, asset_indices=asset_indices_val)

    if X_test is not None:
        asset_indices_test = dataset.row_pairs[test_idx]
        X_test = scaler.transform(X_test, asset_indices=asset_indices_test)

    mx.random.seed(config.seed)

    model = HazeAIMultiHorizonMlp(
        input_dim=X_train.shape[1],
        n_horizons=len(dataset.horizons),
        hidden_sizes=list(config.hidden_sizes),
        dropout=float(config.dropout),
        head_dropout=float(config.head_dropout),
    )

    optimizer = optim.AdamW(
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    loss_and_grad = nn.value_and_grad(
        model,
        lambda m, Xb, yb_dir, yb_ret: _joint_loss(
            m,
            Xb,
            yb_dir,
            yb_ret,
            direction_weight=config.direction_loss_weight,
            return_weight=config.return_loss_weight,
        ),
    )

    best_val_loss = float("inf")
    best_params: dict | None = None
    bad_epochs = 0
    rng = np.random.default_rng(config.seed)

    for _epoch in range(int(config.epochs)):
        perm = rng.permutation(X_train.shape[0])
        train_batches = _batches(perm, config.batch_size)

        for batch_perm in train_batches:
            Xb = mx.array(X_train[batch_perm])
            yb_dir = mx.array(y_dir_train[batch_perm])
            yb_ret = mx.array(y_ret_train[batch_perm])

            loss, grads = loss_and_grad(model, Xb, yb_dir, yb_ret)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

        val_metrics = _evaluate_hazeai(model, X_val, y_dir_val, y_ret_val)
        val_loss = (
            config.direction_loss_weight * val_metrics["direction_loss"]
            + config.return_loss_weight * val_metrics["return_mae"]
        )

        if val_loss + 1e-9 < best_val_loss:
            best_val_loss = val_loss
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

    train_metrics = _evaluate_hazeai(model, X_train, y_dir_train, y_ret_train)
    val_metrics = _evaluate_hazeai(model, X_val, y_dir_val, y_ret_val)
    test_metrics = {}
    if X_test is not None and y_dir_test is not None and y_ret_test is not None:
        test_metrics = _evaluate_hazeai(model, X_test, y_dir_test, y_ret_test)

    metadata = HazeAIMlxMetadata(
        created_at=datetime.now(UTC).isoformat(),
        model_type="mlx_hazeai_mlp",
        task="multi_horizon_multihead",
        input_dim=int(X_train.shape[1]),
        hidden_sizes=list(config.hidden_sizes),
        dropout=float(config.dropout),
        head_dropout=float(config.head_dropout),
        n_timeframes=len(dataset.timeframes),
        n_features=len(dataset.feature_names),
        n_horizons=len(dataset.horizons),
        timeframes=list(dataset.timeframes),
        horizons=list(dataset.horizons),
        feature_names=list(dataset.feature_names),
        horizon_candles=list(dataset.horizon_candles),
        pairs=list(dataset.pairs),
        timeframe=dataset.timeframe,
        direction_threshold=float(dataset.direction_threshold),
        train_size=int(train_idx.size),
        val_size=int(val_idx.size),
        test_size=int(test_idx.size),
        metrics={
            "direction": {
                "train_acc": train_metrics["direction_acc"],
                "val_acc": val_metrics["direction_acc"],
                **({"test_acc": test_metrics["direction_acc"]} if test_metrics else {}),
            },
            "return": {
                "train_mae": train_metrics["return_mae"],
                "val_mae": val_metrics["return_mae"],
                **({"test_mae": test_metrics["return_mae"]} if test_metrics else {}),
            },
        },
    )

    _save_hazeai_artifact(
        output_dir=output_dir,
        model=model,
        metadata=metadata,
        scaler=scaler,
    )

    return metadata


def _save_hazeai_artifact(
    *,
    output_dir: Path,
    model: HazeAIMultiHorizonMlp,
    metadata: HazeAIMlxMetadata,
    scaler: HybridScaler,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "weights.npz"
    meta_path = output_dir / "metadata.json"

    flat_params = dict(mlx_utils.tree_flatten(model.parameters()))
    mx.savez(str(weights_path), **flat_params)
    meta_path.write_text(json.dumps(asdict(metadata), indent=2, sort_keys=True), encoding="utf-8")
    scaler.save(output_dir)


def load_hazeai_artifact(
    output_dir: Path,
) -> tuple[HazeAIMultiHorizonMlp, HazeAIMlxMetadata, HybridScaler]:
    meta_path = output_dir / "metadata.json"
    weights_path = output_dir / "weights.npz"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing HazeAI artifact files in: {output_dir}")

    metadata_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = HazeAIMlxMetadata(**metadata_dict)

    model = HazeAIMultiHorizonMlp(
        input_dim=int(metadata.input_dim),
        n_horizons=int(metadata.n_horizons),
        hidden_sizes=list(metadata.hidden_sizes),
        dropout=float(metadata.dropout),
        head_dropout=float(metadata.head_dropout),
    )
    loaded = mx.load(str(weights_path))
    nested = mlx_utils.tree_unflatten(loaded)
    model.update(nested)
    mx.eval(model.parameters())

    scaler = HybridScaler.load(output_dir)
    return model, metadata, scaler


class HazeAIMlxPredictor:
    def __init__(self, model_dir: Path) -> None:
        self.model, self.metadata, self.scaler = load_hazeai_artifact(model_dir)

    def _prepare_features(
        self,
        dataframe,
        *,
        pair: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feature_names_flat = [
            f"tf_{tf}_{feature}"
            for tf in self.metadata.timeframes
            for feature in self.metadata.feature_names
        ]

        missing = [col for col in feature_names_flat if col not in dataframe.columns]
        if missing:
            raise ValueError(f"Missing features for inference: {missing}")

        feature_df = dataframe[feature_names_flat].copy()
        for col in feature_df.columns:
            if feature_df[col].dtype == "bool":
                feature_df[col] = feature_df[col].astype("int64")
            elif feature_df[col].dtype == "object":
                feature_df[col] = np.asarray(pd.factorize(feature_df[col])[0], dtype=np.int64)

        valid_mask = feature_df.notna().all(axis=1).to_numpy()
        X_flat = feature_df.to_numpy(dtype=np.float32)

        if pair is not None:
            asset_indices = np.array([pair] * len(feature_df))
        elif "pair" in dataframe.columns:
            asset_indices = dataframe["pair"].to_numpy()
        else:
            asset_indices = np.array(["UNKNOWN"] * len(feature_df))

        return X_flat, valid_mask, asset_indices

    def predict_dataframe(
        self,
        dataframe,
        *,
        output_prefix: str,
        pair: str | None = None,
    ):
        X_flat, valid_mask, asset_indices = self._prepare_features(dataframe, pair=pair)
        direction_probs = np.full(
            (len(dataframe), self.metadata.n_horizons, 3), np.nan, dtype=np.float32
        )
        expected_returns = np.full(
            (len(dataframe), self.metadata.n_horizons), np.nan, dtype=np.float32
        )

        if valid_mask.any():
            X_scaled = self.scaler.transform(X_flat[valid_mask], asset_indices=asset_indices[valid_mask])
            logits, ret_pred = self.model(mx.array(X_scaled))
            probs = mx.softmax(logits, axis=-1)
            direction_probs[valid_mask] = np.asarray(probs, dtype=np.float32)
            expected_returns[valid_mask] = np.asarray(ret_pred, dtype=np.float32)

        for h_idx, horizon in enumerate(self.metadata.horizons):
            dataframe[f"{output_prefix}_dir_{horizon}_bear"] = direction_probs[:, h_idx, 0]
            dataframe[f"{output_prefix}_dir_{horizon}_neutral"] = direction_probs[:, h_idx, 1]
            dataframe[f"{output_prefix}_dir_{horizon}_bull"] = direction_probs[:, h_idx, 2]
            dataframe[f"{output_prefix}_ret_{horizon}"] = expected_returns[:, h_idx]

        return dataframe


__all__ = [
    "HazeAIMlxConfig",
    "HazeAIMlxMetadata",
    "HazeAIMlxPredictor",
    "train_hazeai_mlx",
    "load_hazeai_artifact",
]
