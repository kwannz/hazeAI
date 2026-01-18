"""
Unit tests for HybridScaler.

Tests the two-tier normalization strategy for multi-asset datasets.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from haze.models.training.scalers import HybridScaler


class TestHybridScaler:
    """Test suite for HybridScaler class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample multi-asset data for testing."""
        # 82 features: 70 asset-specific + 9 global + 3 one-hot
        n_samples = 100
        n_features = 82

        # Generate synthetic data
        X = np.random.randn(n_samples, n_features).astype(np.float32)

        # Asset indices
        asset_indices = np.array(["BTC/USDT:USDT"] * 40 + ["ETH/USDT:USDT"] * 35 + ["SOL/USDT:USDT"] * 25)

        # Feature names (matching actual feature set)
        feature_names = [
            # 70 asset-specific features
            "ret_1", "vol_48", "atr_pct", "volume_z_48", "trend_strength",
            "regime_id", "cost_bps", "liq_score", "price_vs_vwap_48", "basis",
            "funding_rate", "ai_st_direction", "ai_st_knn_prediction", "ai_st_atr",
            "ai_st_dist", "ai_st_start_trend_up", "ai_st_start_trend_down",
            "ai_st_trend_up", "ai_st_trend_down", "macd_hist",
        ] + [f"feature_{i}" for i in range(50)]  # Pad to 70

        # 9 global features
        feature_names += [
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

        # 3 one-hot features
        feature_names += ["asset_BTC", "asset_ETH", "asset_SOL"]

        return X, asset_indices, feature_names

    def test_initialization(self, sample_data):
        """Test HybridScaler initialization."""
        _, _, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)

        assert len(scaler.feature_names) == 82
        assert len(scaler.global_indices) == 9
        assert len(scaler.onehot_indices) == 3
        assert len(scaler.asset_specific_indices) == 70
        assert not scaler.is_fitted

    def test_fit_transform(self, sample_data):
        """Test fit_transform method."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        X_scaled = scaler.fit_transform(X, asset_indices=asset_indices)

        assert X_scaled.shape == X.shape
        assert scaler.is_fitted
        assert scaler.global_scaler is not None
        assert len(scaler.asset_scalers) == 3  # BTC, ETH, SOL

        # Check global features are scaled
        global_features = X_scaled[:, scaler.global_indices]
        assert not np.allclose(global_features, X[:, scaler.global_indices])

        # Check one-hot features are unchanged
        onehot_features = X_scaled[:, scaler.onehot_indices]
        assert np.allclose(onehot_features, X[:, scaler.onehot_indices])

    def test_fit_and_transform_separately(self, sample_data):
        """Test fit() and transform() called separately."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)

        # Fit
        scaler.fit(X, asset_indices=asset_indices)
        assert scaler.is_fitted

        # Transform
        X_scaled = scaler.transform(X, asset_indices=asset_indices)
        assert X_scaled.shape == X.shape

    def test_transform_before_fit_raises_error(self, sample_data):
        """Test that transform() before fit() raises error."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)

        with pytest.raises(RuntimeError, match="must be fitted"):
            scaler.transform(X, asset_indices=asset_indices)

    def test_per_asset_scaling(self, sample_data):
        """Test that assets are scaled independently."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        X_scaled = scaler.fit_transform(X, asset_indices=asset_indices)

        # Extract BTC and ETH data
        btc_mask = asset_indices == "BTC/USDT:USDT"
        eth_mask = asset_indices == "ETH/USDT:USDT"

        # Get asset-specific features for BTC and ETH
        btc_features = X_scaled[btc_mask][:, scaler.asset_specific_indices]
        eth_features = X_scaled[eth_mask][:, scaler.asset_specific_indices]

        # Check that means are close to 0 and stds close to 1 (per asset)
        assert np.abs(btc_features.mean()) < 0.2
        assert np.abs(btc_features.std() - 1.0) < 0.3

        assert np.abs(eth_features.mean()) < 0.2
        assert np.abs(eth_features.std() - 1.0) < 0.3

    def test_global_scaling(self, sample_data):
        """Test that global features are scaled across all assets."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        X_scaled = scaler.fit_transform(X, asset_indices=asset_indices)

        # Get global features
        global_features = X_scaled[:, scaler.global_indices]

        # Check overall mean ~0 and std ~1
        assert np.abs(global_features.mean()) < 0.2
        assert np.abs(global_features.std() - 1.0) < 0.3

    def test_save_and_load(self, sample_data):
        """Test save() and load() methods."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        scaler.fit(X, asset_indices=asset_indices)

        with tempfile.TemporaryDirectory() as tmpdir:
            scaler_dir = Path(tmpdir)

            # Save
            scaler.save(scaler_dir)

            # Check files exist
            assert (scaler_dir / "hybrid_scaler_config.json").exists()
            assert (scaler_dir / "global_scaler.npz").exists()
            assert (scaler_dir / "asset_scaler_BTC/USDT:USDT.npz").exists()
            assert (scaler_dir / "asset_scaler_ETH/USDT:USDT.npz").exists()
            assert (scaler_dir / "asset_scaler_SOL/USDT:USDT.npz").exists()

            # Load
            loaded_scaler = HybridScaler.load(scaler_dir)

            assert loaded_scaler.is_fitted
            assert len(loaded_scaler.feature_names) == 82
            assert len(loaded_scaler.asset_scalers) == 3

            # Test loaded scaler produces same output
            X_scaled_original = scaler.transform(X, asset_indices=asset_indices)
            X_scaled_loaded = loaded_scaler.transform(X, asset_indices=asset_indices)

            np.testing.assert_allclose(X_scaled_original, X_scaled_loaded, rtol=1e-5)

    def test_save_before_fit_raises_error(self, sample_data):
        """Test that save() before fit() raises error."""
        _, _, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(RuntimeError, match="Cannot save unfitted"):
                scaler.save(Path(tmpdir))

    def test_get_config(self, sample_data):
        """Test get_config() method."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)

        # Before fitting
        config_before = scaler.get_config()
        assert config_before["n_features"] == 82
        assert config_before["n_global_features"] == 9
        assert config_before["n_asset_specific_features"] == 70
        assert config_before["n_onehot_features"] == 3
        assert not config_before["is_fitted"]

        # After fitting
        scaler.fit(X, asset_indices=asset_indices)
        config_after = scaler.get_config()
        assert config_after["is_fitted"]
        assert len(config_after["asset_keys"]) == 3

    def test_unknown_asset_in_transform_raises_error(self, sample_data):
        """Test that transform() with unknown asset raises error."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        scaler.fit(X, asset_indices=asset_indices)

        # Create new data with unknown asset
        X_new = np.random.randn(10, 82).astype(np.float32)
        asset_indices_new = np.array(["UNKNOWN/USDT:USDT"] * 10)

        with pytest.raises(ValueError, match="not seen during fit"):
            scaler.transform(X_new, asset_indices=asset_indices_new)

    def test_feature_dimension_mismatch_raises_error(self, sample_data):
        """Test that wrong feature dimension raises error."""
        X, asset_indices, feature_names = sample_data

        scaler = HybridScaler(feature_names=feature_names)
        scaler.fit(X, asset_indices=asset_indices)

        # Create data with wrong dimension
        X_wrong = np.random.randn(10, 50).astype(np.float32)
        asset_indices_wrong = np.array(["BTC/USDT:USDT"] * 10)

        with pytest.raises(ValueError, match="expected 82"):
            scaler.transform(X_wrong, asset_indices=asset_indices_wrong)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
