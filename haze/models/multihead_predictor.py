"""
MLX Multi-Head predictor for direction + return outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import mlx.core as mx
except Exception as e:  # pragma: no cover
    raise ImportError(
        "MLX backend is required for multi-head inference. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e

from haze.models.training.mlx_multihead_trainer import load_multihead_artifact
from haze.models.training.scalers import HybridScaler


class MultiHeadPredictor:
    def __init__(self, model_dir: Path, *, feature_names: list[str] | None = None) -> None:
        self.model, self.metadata = load_multihead_artifact(model_dir)
        self.scaler = HybridScaler.load(model_dir)
        self.feature_names = feature_names or list(self.metadata.feature_names)

    def _prepare_features(
        self,
        dataframe: pd.DataFrame,
        *,
        pair: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        X = feature_df.to_numpy(dtype=np.float32)

        if pair is not None:
            asset_indices = np.array([pair] * len(feature_df))
        elif "pair" in dataframe.columns:
            asset_indices = dataframe["pair"].to_numpy()
        else:
            asset_indices = np.array(["UNKNOWN"] * len(feature_df))

        return X, valid_mask, asset_indices

    def predict_dataframe(
        self,
        dataframe: pd.DataFrame,
        *,
        direction_prefix: str,
        return_column: str,
        pair: str | None = None,
    ) -> pd.DataFrame:
        X, valid_mask, asset_indices = self._prepare_features(dataframe, pair=pair)

        direction_probs = np.full((len(dataframe), 3), np.nan, dtype=np.float32)
        expected_returns = np.full(len(dataframe), np.nan, dtype=np.float32)

        if valid_mask.any():
            X_scaled = self.scaler.transform(X[valid_mask], asset_indices=asset_indices[valid_mask])
            logits, ret_pred = self.model(mx.array(X_scaled))
            probs = mx.softmax(logits, axis=-1)
            direction_probs[valid_mask] = np.asarray(probs, dtype=np.float32)
            expected_returns[valid_mask] = np.asarray(ret_pred, dtype=np.float32).reshape(-1)

        dataframe[f"{direction_prefix}_bear"] = direction_probs[:, 0]
        dataframe[f"{direction_prefix}_neutral"] = direction_probs[:, 1]
        dataframe[f"{direction_prefix}_bull"] = direction_probs[:, 2]
        dataframe[return_column] = expected_returns
        return dataframe


__all__ = ["MultiHeadPredictor"]
