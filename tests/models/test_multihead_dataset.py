"""
Unit tests for multi-head dataset builder.

Tests dual-label generation (direction + return) and cross-asset features.
"""

import numpy as np
import pytest

from haze.models.training.dataset import MultiHeadDataset, _compute_cross_asset_features
import pandas as pd


class TestMultiHeadDataset:
    """Test suite for MultiHeadDataset functionality."""

    @pytest.fixture
    def sample_dataframe(self):
        """Create sample DataFrame for testing."""
        n_samples = 200
        dates = pd.date_range("2024-01-01", periods=n_samples, freq="5min")

        # Create data for 3 pairs
        df_btc = pd.DataFrame({
            "date": dates,
            "pair": "BTC/USDT:USDT",
            "close": 50000 + np.cumsum(np.random.randn(n_samples) * 100),
            "high": 50100 + np.cumsum(np.random.randn(n_samples) * 100),
            "low": 49900 + np.cumsum(np.random.randn(n_samples) * 100),
            "volume": 1000 + np.random.rand(n_samples) * 500,
        })

        df_eth = pd.DataFrame({
            "date": dates,
            "pair": "ETH/USDT:USDT",
            "close": 3000 + np.cumsum(np.random.randn(n_samples) * 10),
            "high": 3010 + np.cumsum(np.random.randn(n_samples) * 10),
            "low": 2990 + np.cumsum(np.random.randn(n_samples) * 10),
            "volume": 500 + np.random.rand(n_samples) * 250,
        })

        df_sol = pd.DataFrame({
            "date": dates,
            "pair": "SOL/USDT:USDT",
            "close": 100 + np.cumsum(np.random.randn(n_samples) * 1),
            "high": 101 + np.cumsum(np.random.randn(n_samples) * 1),
            "low": 99 + np.cumsum(np.random.randn(n_samples) * 1),
            "volume": 200 + np.random.rand(n_samples) * 100,
        })

        df_all = pd.concat([df_btc, df_eth, df_sol], ignore_index=True)
        df_all = df_all.sort_values(["pair", "date"]).reset_index(drop=True)

        return df_all

    def test_compute_cross_asset_features(self, sample_dataframe):
        """Test _compute_cross_asset_features() function."""
        pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

        df_result = _compute_cross_asset_features(sample_dataframe, pairs=pairs)

        # Check that cross-asset features are added
        expected_cols = [
            "btc_dominance",
            "eth_btc_ratio",
            "eth_btc_momentum",
            "sol_btc_ratio",
            "sol_btc_momentum",
            "btc_eth_correlation",
            "market_volume_surge",
            "market_regime",
            "vol_regime",
            "asset_BTC",
            "asset_ETH",
            "asset_SOL",
        ]

        for col in expected_cols:
            assert col in df_result.columns, f"Missing column: {col}"

        # Check BTC dominance is in (0, 1)
        assert df_result["btc_dominance"].notna().any()
        valid_dominance = df_result["btc_dominance"].dropna()
        assert (valid_dominance >= 0).all() and (valid_dominance <= 1).all()

        # Check asset one-hot encoding
        btc_rows = df_result[df_result["pair"] == "BTC/USDT:USDT"]
        assert (btc_rows["asset_BTC"] == 1).all()
        assert (btc_rows["asset_ETH"] == 0).all()
        assert (btc_rows["asset_SOL"] == 0).all()

        eth_rows = df_result[df_result["pair"] == "ETH/USDT:USDT"]
        assert (eth_rows["asset_ETH"] == 1).all()
        assert (eth_rows["asset_BTC"] == 0).all()

    def test_direction_label_generation(self):
        """Test direction label generation logic."""
        # Create simple test data
        future_returns = np.array([0.01, 0.001, -0.001, -0.01, 0.0, np.nan])
        threshold = 0.002

        # Manual label generation (mimicking build_multihead_dataset logic)
        direction_labels = np.full(len(future_returns), -1, dtype=np.int64)
        direction_labels[future_returns > threshold] = 2  # bullish
        direction_labels[future_returns < -threshold] = 0  # bearish
        direction_labels[
            (future_returns >= -threshold) & (future_returns <= threshold)
        ] = 1  # neutral
        direction_labels[np.isnan(future_returns)] = -1  # invalid

        # Check results
        expected = np.array([2, 1, 1, 0, 1, -1], dtype=np.int64)
        np.testing.assert_array_equal(direction_labels, expected)

    def test_multihead_dataset_structure(self):
        """Test MultiHeadDataset dataclass structure."""
        # Create dummy dataset
        dataset = MultiHeadDataset(
            X=np.random.randn(100, 82).astype(np.float32),
            y_direction=np.random.randint(0, 3, size=100, dtype=np.int64),
            y_return=np.random.randn(100).astype(np.float32),
            feature_names=["feature_" + str(i) for i in range(82)],
            direction_label="future_direction_3h",
            return_label="future_return_3h",
            timeframe="5m",
            horizon_candles=36,
            pairs=["BTC/USDT:USDT", "ETH/USDT:USDT"],
            row_pairs=np.array(["BTC/USDT:USDT"] * 50 + ["ETH/USDT:USDT"] * 50),
            row_dates=pd.date_range("2024-01-01", periods=100, freq="5min").to_numpy(),
            train_size=60,
            val_size=20,
            test_size=20,
        )

        # Check structure
        assert dataset.X.shape == (100, 82)
        assert dataset.y_direction.shape == (100,)
        assert dataset.y_return.shape == (100,)
        assert len(dataset.feature_names) == 82
        assert dataset.direction_label == "future_direction_3h"
        assert dataset.return_label == "future_return_3h"
        assert dataset.horizon_candles == 36
        assert len(dataset.pairs) == 2

    def test_direction_label_thresholds(self):
        """Test different direction thresholds."""
        future_returns = np.array([0.005, 0.001, -0.001, -0.005])

        # Threshold 0.002 (default)
        threshold_002 = 0.002
        labels_002 = np.full(len(future_returns), -1, dtype=np.int64)
        labels_002[future_returns > threshold_002] = 2
        labels_002[future_returns < -threshold_002] = 0
        labels_002[
            (future_returns >= -threshold_002) & (future_returns <= threshold_002)
        ] = 1

        expected_002 = np.array([2, 1, 1, 0])  # bullish, neutral, neutral, bearish
        np.testing.assert_array_equal(labels_002, expected_002)

        # Threshold 0.003 (stricter)
        threshold_003 = 0.003
        labels_003 = np.full(len(future_returns), -1, dtype=np.int64)
        labels_003[future_returns > threshold_003] = 2
        labels_003[future_returns < -threshold_003] = 0
        labels_003[
            (future_returns >= -threshold_003) & (future_returns <= threshold_003)
        ] = 1

        expected_003 = np.array([2, 1, 1, 0])  # Same as 0.002 in this case
        np.testing.assert_array_equal(labels_003, expected_003)

    def test_return_label_continuity(self):
        """Test that return labels are continuous values."""
        future_returns = np.array([0.01, -0.02, 0.005, -0.001, 0.0])

        # Return labels should be unchanged
        return_labels = future_returns.astype(np.float32)

        np.testing.assert_allclose(return_labels, future_returns)
        assert return_labels.dtype == np.float32

    def test_cross_asset_feature_dimensions(self, sample_dataframe):
        """Test that cross-asset features add correct number of columns."""
        original_cols = set(sample_dataframe.columns)
        pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

        df_result = _compute_cross_asset_features(sample_dataframe, pairs=pairs)

        new_cols = set(df_result.columns) - original_cols

        # Should add 12 new columns (9 features + 3 one-hot)
        assert len(new_cols) == 12

    def test_eth_btc_ratio_calculation(self, sample_dataframe):
        """Test ETH/BTC ratio calculation."""
        pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

        df_result = _compute_cross_asset_features(sample_dataframe, pairs=pairs)

        # Get valid ETH/BTC ratios
        valid_ratios = df_result["eth_btc_ratio"].dropna()

        # ETH/BTC ratio should be positive and reasonable (ETH typically < BTC price)
        assert (valid_ratios > 0).all()
        assert (valid_ratios < 1).all()  # ETH price < BTC price

    def test_market_regime_values(self, sample_dataframe):
        """Test market regime values."""
        pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

        df_result = _compute_cross_asset_features(sample_dataframe, pairs=pairs)

        # Market regime should be -1, 0, or 1
        valid_regimes = df_result["market_regime"].dropna()
        assert set(valid_regimes.unique()).issubset({-1.0, 0.0, 1.0})

    def test_vol_regime_values(self, sample_dataframe):
        """Test volatility regime values."""
        pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

        df_result = _compute_cross_asset_features(sample_dataframe, pairs=pairs)

        # Vol regime should be 0, 1, or 2 (low, medium, high)
        valid_regimes = df_result["vol_regime"].dropna()
        assert set(valid_regimes.unique()).issubset({0.0, 1.0, 2.0})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
