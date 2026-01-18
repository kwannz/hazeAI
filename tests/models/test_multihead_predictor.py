"""
Unit tests for MultiHeadPredictor.

Tests inference interface and dataframe integration.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

if MLX_AVAILABLE:
    from haze.models.multihead_predictor import MultiHeadPredictor
    from haze.models.training.mlx_multihead_trainer import (
        MultiHeadMlp,
        MultiHeadModelMetadata,
        _save_multihead_artifact,
    )
    from haze.models.training.scalers import HybridScaler


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX not available")
class TestMultiHeadPredictor:
    """Test suite for MultiHeadPredictor class."""

    @pytest.fixture
    def sample_model_artifacts(self):
        """Create sample model artifacts for testing."""
        input_dim = 82

        # Create model
        model = MultiHeadMlp(
            input_dim=input_dim,
            shared_hidden_sizes=[64, 32],
            direction_hidden_sizes=[16],
            return_hidden_sizes=[16],
            dropout=0.1,
            head_dropout=0.05,
        )

        # Create metadata
        feature_names = [f"feature_{i}" for i in range(70)]
        feature_names += [
            "btc_dominance", "eth_btc_ratio", "eth_btc_momentum",
            "sol_btc_ratio", "sol_btc_momentum", "btc_eth_correlation",
            "market_volume_surge", "market_regime", "vol_regime"
        ]
        feature_names += ["asset_BTC", "asset_ETH", "asset_SOL"]

        metadata = MultiHeadModelMetadata(
            created_at="2026-01-17T12:00:00Z",
            model_type="mlx_multihead_mlp",
            task="multihead",
            input_dim=input_dim,
            architecture={
                "shared_hidden_sizes": [64, 32],
                "direction_hidden_sizes": [16],
                "return_hidden_sizes": [16],
                "dropout": 0.1,
            },
            feature_names=feature_names,
            direction_label="future_direction_3h",
            return_label="future_return_3h",
            timeframe="5m",
            horizon_candles=36,
            pairs=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
            direction_threshold=0.002,
            train_size=1000,
            val_size=200,
            test_size=200,
            metrics={
                "direction": {"val_acc": 0.56, "test_acc": 0.55},
                "return": {"val_mae": 0.008, "test_mae": 0.009},
            },
            scaler_mean=[],
            scaler_std=[],
        )

        # Create scaler
        scaler = HybridScaler(feature_names=feature_names)
        X_dummy = np.random.randn(100, input_dim).astype(np.float32)
        asset_indices_dummy = np.array(
            ["BTC/USDT:USDT"] * 40 + ["ETH/USDT:USDT"] * 30 + ["SOL/USDT:USDT"] * 30
        )
        scaler.fit(X_dummy, asset_indices=asset_indices_dummy)

        return model, metadata, scaler

    @pytest.fixture
    def saved_model_dir(self, sample_model_artifacts):
        """Save model to temporary directory and return path."""
        model, metadata, scaler = sample_model_artifacts

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            _save_multihead_artifact(
                output_dir=model_dir, model=model, metadata=metadata, scaler=scaler
            )
            yield model_dir

    def test_predictor_initialization(self, saved_model_dir):
        """Test MultiHeadPredictor initialization."""
        predictor = MultiHeadPredictor(saved_model_dir)

        assert predictor.model is not None
        assert predictor.metadata is not None
        assert predictor.scaler is not None
        assert len(predictor.feature_names) == 82

    def test_predict_output_format(self, saved_model_dir):
        """Test predict() output format."""
        predictor = MultiHeadPredictor(saved_model_dir)

        # Create sample dataframe
        n_samples = 10
        df = pd.DataFrame({
            "pair": ["BTC/USDT:USDT"] * n_samples,
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [1] * n_samples,
            "asset_ETH": [0] * n_samples,
            "asset_SOL": [0] * n_samples,
        })

        predictions = predictor.predict(df)

        # Check output format
        assert "direction_probs" in predictions
        assert "expected_return" in predictions

        # Check shapes
        assert predictions["direction_probs"].shape == (n_samples, 3)
        assert predictions["expected_return"].shape == (n_samples,)

    def test_predict_probabilities_valid(self, saved_model_dir):
        """Test that direction probabilities are valid."""
        predictor = MultiHeadPredictor(saved_model_dir)

        n_samples = 10
        df = pd.DataFrame({
            "pair": ["ETH/USDT:USDT"] * n_samples,
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [0] * n_samples,
            "asset_ETH": [1] * n_samples,
            "asset_SOL": [0] * n_samples,
        })

        predictions = predictor.predict(df)

        direction_probs = predictions["direction_probs"]

        # Check probabilities are in [0, 1]
        assert (direction_probs >= 0).all()
        assert (direction_probs <= 1).all()

        # Check probabilities sum to 1 for each row
        prob_sums = direction_probs.sum(axis=1)
        np.testing.assert_allclose(prob_sums, np.ones(n_samples), rtol=1e-5)

    def test_predict_dataframe_adds_columns(self, saved_model_dir):
        """Test that predict_dataframe() adds correct columns."""
        predictor = MultiHeadPredictor(saved_model_dir)

        n_samples = 10
        df = pd.DataFrame({
            "pair": ["SOL/USDT:USDT"] * n_samples,
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [0] * n_samples,
            "asset_ETH": [0] * n_samples,
            "asset_SOL": [1] * n_samples,
        })

        df_result = predictor.predict_dataframe(df)

        # Check columns are added
        expected_cols = [
            "ml_dir_prob_bearish",
            "ml_dir_prob_neutral",
            "ml_dir_prob_bullish",
            "ml_expected_return",
        ]

        for col in expected_cols:
            assert col in df_result.columns

    def test_predict_with_nan_features(self, saved_model_dir):
        """Test prediction with NaN features."""
        predictor = MultiHeadPredictor(saved_model_dir)

        n_samples = 10
        df = pd.DataFrame({
            "pair": ["BTC/USDT:USDT"] * n_samples,
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [1] * n_samples,
            "asset_ETH": [0] * n_samples,
            "asset_SOL": [0] * n_samples,
        })

        # Add NaN to some rows
        df.loc[2, "feature_0"] = np.nan
        df.loc[5, "btc_dominance"] = np.nan

        predictions = predictor.predict(df)

        # Check NaN rows have NaN predictions
        assert np.isnan(predictions["direction_probs"][2]).all()
        assert np.isnan(predictions["expected_return"][2])
        assert np.isnan(predictions["direction_probs"][5]).all()
        assert np.isnan(predictions["expected_return"][5])

        # Check valid rows have valid predictions
        assert not np.isnan(predictions["direction_probs"][0]).any()
        assert not np.isnan(predictions["expected_return"][0])

    def test_predict_missing_features_raises_error(self, saved_model_dir):
        """Test that missing features raise error."""
        predictor = MultiHeadPredictor(saved_model_dir)

        # Create dataframe with missing features
        df = pd.DataFrame({
            "pair": ["BTC/USDT:USDT"] * 10,
            "feature_0": np.random.randn(10),
            # Missing all other features
        })

        with pytest.raises(ValueError, match="Missing features"):
            predictor.predict(df)

    def test_predict_custom_column_names(self, saved_model_dir):
        """Test predict_dataframe with custom column names."""
        predictor = MultiHeadPredictor(saved_model_dir)

        n_samples = 10
        df = pd.DataFrame({
            "pair": ["BTC/USDT:USDT"] * n_samples,
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [1] * n_samples,
            "asset_ETH": [0] * n_samples,
            "asset_SOL": [0] * n_samples,
        })

        df_result = predictor.predict_dataframe(
            df,
            direction_prefix="custom_dir_prob",
            return_column="custom_return",
        )

        # Check custom column names
        assert "custom_dir_prob_bearish" in df_result.columns
        assert "custom_dir_prob_neutral" in df_result.columns
        assert "custom_dir_prob_bullish" in df_result.columns
        assert "custom_return" in df_result.columns

    def test_predict_without_pair_column(self, saved_model_dir):
        """Test prediction without 'pair' column (should use fallback)."""
        predictor = MultiHeadPredictor(saved_model_dir)

        n_samples = 10
        df = pd.DataFrame({
            # No 'pair' column
            **{f"feature_{i}": np.random.randn(n_samples) for i in range(70)},
            "btc_dominance": np.random.rand(n_samples),
            "eth_btc_ratio": np.random.rand(n_samples),
            "eth_btc_momentum": np.random.randn(n_samples),
            "sol_btc_ratio": np.random.rand(n_samples),
            "sol_btc_momentum": np.random.randn(n_samples),
            "btc_eth_correlation": np.random.randn(n_samples),
            "market_volume_surge": np.random.rand(n_samples) + 0.5,
            "market_regime": np.random.choice([-1, 0, 1], n_samples),
            "vol_regime": np.random.choice([0, 1, 2], n_samples),
            "asset_BTC": [1] * n_samples,
            "asset_ETH": [0] * n_samples,
            "asset_SOL": [0] * n_samples,
        })

        # Should not raise error (uses "UNKNOWN" as fallback)
        predictions = predictor.predict(df)

        assert predictions["direction_probs"].shape == (n_samples, 3)
        assert predictions["expected_return"].shape == (n_samples,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
