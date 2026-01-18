"""
M4ProMax training/prediction entrypoint (MLX only).

Provides minimal wrappers used by haze.py and strategy integration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from haze.models.training.dataset import (
    build_hazeai_dataset,
    build_multihead_dataset,
    build_supervised_dataset,
)
from haze.models.training.mlx_hazeai_trainer import HazeAIMlxConfig, train_hazeai_mlx
from haze.models.training.mlx_multihead_trainer import (
    MultiHeadMlpConfig,
    train_multihead_mlp,
)
from haze.models.training.mlx_trainer import (
    MlxMlpConfig,
    load_mlx_artifact,
    train_mlx_mlp,
    predict_mlx_mlp,
)

logger = logging.getLogger(__name__)


class M4ProMaxTrainer:
    def __init__(
        self,
        *,
        features: list[str] | None,
        label: str | None,
        model_type: str | None,
        accelerator: str | None,
        backend: str | None,
        distributed: bool | None,
    ) -> None:
        self.features = features or []
        self.label = label
        self.model_type = model_type or "mlx_mlp"
        self.accelerator = accelerator or "auto"
        self.backend = backend or "default"
        self.distributed = bool(distributed)

        logger.info("Initializing M4ProMaxTrainer")
        logger.info("  Features: %s", self.features)
        logger.info("  Label: %s", self.label)
        logger.info("  Model type: %s", self.model_type)
        logger.info("  Accelerator: %s", self.accelerator)
        logger.info("  Backend: %s", self.backend)
        logger.info("  Distributed: %s", self.distributed)

    def train_local(
        self,
        *,
        pairs: list[str],
        timeframe: str,
        datadir: Path,
        output_dir: Path,
        label: str,
        features: list[str] | None,
        include_mark: bool,
        include_funding: bool,
        fee_bps: float,
        direction_threshold: float,
        mlx_config: MlxMlpConfig,
    ):
        dataset = build_supervised_dataset(
            pairs=pairs,
            timeframe=timeframe,
            datadir=datadir,
            label=label,
            features=features,
            include_mark=include_mark,
            include_funding=include_funding,
            fee_bps=fee_bps,
            direction_threshold=direction_threshold,
        )
        return train_mlx_mlp(dataset, config=mlx_config, output_dir=output_dir)

    def train_local_multihead(
        self,
        *,
        pairs: list[str],
        timeframe: str,
        datadir: Path,
        output_dir: Path,
        horizon: str,
        features: list[str] | None,
        include_mark: bool,
        include_funding: bool,
        fee_bps: float,
        direction_threshold: float,
        config: MultiHeadMlpConfig | None = None,
    ):
        dataset = build_multihead_dataset(
            pairs=pairs,
            timeframe=timeframe,
            datadir=datadir,
            horizon=horizon,
            features=features,
            include_mark=include_mark,
            include_funding=include_funding,
            fee_bps=fee_bps,
            direction_threshold=direction_threshold,
        )
        config = config or MultiHeadMlpConfig()
        return train_multihead_mlp(dataset, config=config, output_dir=output_dir)

    def train_local_hazeai(
        self,
        *,
        pairs: list[str],
        timeframe: str,
        datadir: Path,
        output_dir: Path,
        horizons: list[str],
        timeframes: list[str],
        include_mark: bool,
        include_funding: bool,
        fee_bps: float,
        direction_threshold: float,
        train_config: HazeAIMlxConfig,
    ):
        dataset = build_hazeai_dataset(
            pairs=pairs,
            timeframe=timeframe,
            datadir=datadir,
            horizons=horizons,
            timeframes=timeframes,
            include_mark=include_mark,
            include_funding=include_funding,
            fee_bps=fee_bps,
            direction_threshold=direction_threshold,
        )
        return train_hazeai_mlx(dataset, config=train_config, output_dir=output_dir)


class M4ProMaxPredictor:
    def __init__(self, model_dir: Path, feature_names: list[str] | None = None) -> None:
        self.model, self.metadata = load_mlx_artifact(model_dir)
        self.feature_names = feature_names or list(self.metadata.feature_names)

    def predict_dataframe(self, dataframe: pd.DataFrame, *, output_column: str) -> pd.DataFrame:
        missing = [col for col in self.feature_names if col not in dataframe.columns]
        if missing:
            raise ValueError(f"Missing features for inference: {missing}")

        feature_df = dataframe[self.feature_names].copy()
        for col in feature_df.columns:
            if feature_df[col].dtype == "bool":
                feature_df[col] = feature_df[col].astype("int64")
            elif feature_df[col].dtype == "object":
                feature_df[col] = pd.factorize(feature_df[col])[0].astype("int64")

        valid_mask = feature_df.notna().all(axis=1).to_numpy()
        preds = np.full(len(feature_df), np.nan, dtype=np.float32)

        if valid_mask.any():
            X = feature_df.to_numpy(dtype=np.float32)
            preds_valid = predict_mlx_mlp(self.model, self.metadata, X[valid_mask])
            preds[valid_mask] = preds_valid.astype(np.float32)

        dataframe[output_column] = preds
        return dataframe


__all__ = [
    "M4ProMaxTrainer",
    "M4ProMaxPredictor",
]
