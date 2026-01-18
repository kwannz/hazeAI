"""
Hybrid scaler for multi-asset machine learning.

Implements a two-tier normalization strategy:
- Global scaling for cross-asset features (shared market dynamics)
- Asset-specific scaling for coin-specific features (individual behaviors)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler


class HybridScaler:
    """
    Hybrid scaler for multi-asset datasets.

    Applies different normalization strategies based on feature types:
    - Cross-asset features: Global StandardScaler (all assets pooled)
    - Asset-specific features: Per-asset StandardScaler (independent scaling)

    This approach ensures:
    1. Cross-asset features retain comparable magnitudes across assets
    2. Asset-specific features are normalized independently, accounting for
       different volatility/liquidity regimes per coin
    """

    # Features that capture market-wide dynamics (scaled globally)
    GLOBAL_FEATURES = [
        "btc_dominance",
        "eth_btc_ratio",
        "eth_btc_momentum",
        "sol_btc_ratio",
        "sol_btc_momentum",
        "btc_eth_correlation",
        "market_volume_surge",
        "market_regime",
        "vol_regime",
    ]

    # Asset identification features (not scaled)
    ASSET_ONEHOT_FEATURES = [
        "asset_BTC",
        "asset_ETH",
        "asset_SOL",
    ]

    def __init__(self, *, feature_names: list[str]) -> None:
        """
        Initialize HybridScaler.

        Args:
            feature_names: List of all feature column names
        """
        self.feature_names = list(feature_names)
        self.n_features = len(feature_names)

        # Identify feature indices
        self.global_indices = [
            i for i, name in enumerate(feature_names)
            if name in self.GLOBAL_FEATURES
        ]
        self.onehot_indices = [
            i for i, name in enumerate(feature_names)
            if name in self.ASSET_ONEHOT_FEATURES
        ]
        self.asset_specific_indices = [
            i for i in range(self.n_features)
            if i not in self.global_indices and i not in self.onehot_indices
        ]

        # Scalers
        self.global_scaler: StandardScaler | None = None
        self.asset_scalers: dict[str, StandardScaler] = {}

        # Fitted state
        self.is_fitted = False

    @staticmethod
    def _safe_asset_key(asset_key: str) -> str:
        return asset_key.replace("/", "_").replace(":", "_")

    def fit(
        self,
        X: np.ndarray,
        *,
        asset_indices: np.ndarray,
    ) -> HybridScaler:
        """
        Fit scalers on training data.

        Args:
            X: Feature matrix (N, D) where D = len(feature_names)
            asset_indices: Asset labels per row (N,), e.g., ["BTC", "ETH", "SOL", ...]

        Returns:
            self
        """
        if X.shape[1] != self.n_features:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features}"
            )

        # Fit global scaler on cross-asset features (all assets pooled)
        if self.global_indices:
            self.global_scaler = StandardScaler()
            X_global = X[:, self.global_indices]
            self.global_scaler.fit(X_global)

        # Fit per-asset scalers on asset-specific features
        unique_assets = np.unique(asset_indices)
        for asset in unique_assets:
            asset_mask = asset_indices == asset
            X_asset = X[asset_mask][:, self.asset_specific_indices]

            scaler = StandardScaler()
            scaler.fit(X_asset)
            self.asset_scalers[str(asset)] = scaler

        self.is_fitted = True
        return self

    def transform(
        self,
        X: np.ndarray,
        *,
        asset_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Transform features using fitted scalers.

        Args:
            X: Feature matrix (N, D)
            asset_indices: Asset labels per row (N,)

        Returns:
            X_scaled: Scaled feature matrix (N, D)
        """
        if not self.is_fitted:
            raise RuntimeError("HybridScaler must be fitted before transform()")

        if X.shape[1] != self.n_features:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features}"
            )

        X_scaled = X.copy()

        # Transform global features (all rows at once)
        if self.global_indices and self.global_scaler is not None:
            X_scaled[:, self.global_indices] = self.global_scaler.transform(
                X[:, self.global_indices]
            )

        # Transform asset-specific features (per asset)
        unique_assets = np.unique(asset_indices)
        for asset in unique_assets:
            asset_key = str(asset)
            if asset_key not in self.asset_scalers:
                raise ValueError(f"Asset '{asset}' not seen during fit()")

            asset_mask = asset_indices == asset
            X_asset = X[asset_mask][:, self.asset_specific_indices]

            # Use np.ix_ for advanced indexing to assign scaled values
            X_scaled[np.ix_(np.where(asset_mask)[0], self.asset_specific_indices)] = (
                self.asset_scalers[asset_key].transform(X_asset)
            )

        # One-hot features remain unchanged (already 0/1)

        if np.issubdtype(X.dtype, np.floating):
            X_scaled = X_scaled.astype(X.dtype, copy=False)

        return X_scaled

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        asset_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Fit and transform in one step.

        Args:
            X: Feature matrix (N, D)
            asset_indices: Asset labels per row (N,)

        Returns:
            X_scaled: Scaled feature matrix (N, D)
        """
        return self.fit(X, asset_indices=asset_indices).transform(
            X, asset_indices=asset_indices
        )

    def save(self, output_dir: Path) -> None:
        """
        Save scaler state to disk.

        Args:
            output_dir: Directory to save scaler artifacts
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted scaler")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        asset_file_map = {
            asset_key: self._safe_asset_key(asset_key)
            for asset_key in self.asset_scalers.keys()
        }
        config = {
            "feature_names": self.feature_names,
            "global_indices": self.global_indices,
            "onehot_indices": self.onehot_indices,
            "asset_specific_indices": self.asset_specific_indices,
            "asset_keys": list(self.asset_scalers.keys()),
            "asset_file_map": asset_file_map,
        }

        with open(output_dir / "hybrid_scaler_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        # Save global scaler
        if self.global_scaler is not None:
            np.savez_compressed(
                output_dir / "global_scaler.npz",
                mean=self.global_scaler.mean_,
                scale=self.global_scaler.scale_,
            )

        # Save per-asset scalers
        for asset_key, scaler in self.asset_scalers.items():
            np.savez_compressed(
                output_dir / f"asset_scaler_{asset_file_map[asset_key]}.npz",
                mean=scaler.mean_,
                scale=scaler.scale_,
            )

    @classmethod
    def load(cls, scaler_dir: Path) -> HybridScaler:
        """
        Load scaler from disk.

        Args:
            scaler_dir: Directory containing scaler artifacts

        Returns:
            Loaded HybridScaler instance
        """
        scaler_dir = Path(scaler_dir)

        # Load configuration
        with open(scaler_dir / "hybrid_scaler_config.json", encoding="utf-8") as f:
            config = json.load(f)

        scaler = cls(feature_names=config["feature_names"])
        scaler.global_indices = config["global_indices"]
        scaler.onehot_indices = config["onehot_indices"]
        scaler.asset_specific_indices = config["asset_specific_indices"]
        asset_file_map = config.get("asset_file_map", {})

        # Load global scaler
        global_scaler_path = scaler_dir / "global_scaler.npz"
        if global_scaler_path.exists():
            scaler.global_scaler = StandardScaler()
            data = np.load(global_scaler_path)
            scaler.global_scaler.mean_ = data["mean"]
            scaler.global_scaler.scale_ = data["scale"]
            scaler.global_scaler.n_features_in_ = len(scaler.global_indices)

        # Load per-asset scalers
        for asset_key in config["asset_keys"]:
            asset_scaler = StandardScaler()
            file_key = asset_file_map.get(asset_key, asset_key)
            data = np.load(scaler_dir / f"asset_scaler_{file_key}.npz")
            asset_scaler.mean_ = data["mean"]
            asset_scaler.scale_ = data["scale"]
            asset_scaler.n_features_in_ = len(scaler.asset_specific_indices)
            scaler.asset_scalers[asset_key] = asset_scaler

        scaler.is_fitted = True
        return scaler

    def get_config(self) -> dict[str, Any]:
        """
        Get scaler configuration.

        Returns:
            Configuration dictionary
        """
        return {
            "feature_names": self.feature_names,
            "n_features": self.n_features,
            "n_global_features": len(self.global_indices),
            "n_asset_specific_features": len(self.asset_specific_indices),
            "n_onehot_features": len(self.onehot_indices),
            "asset_keys": list(self.asset_scalers.keys()) if self.is_fitted else [],
            "is_fitted": self.is_fitted,
        }


__all__ = ["HybridScaler"]
