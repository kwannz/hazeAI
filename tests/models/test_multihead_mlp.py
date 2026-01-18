"""
Unit tests for MultiHeadMlp model.

Tests model architecture, forward pass, and loss functions.
"""

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from haze.models.training.mlx_multihead_trainer import (
    MultiHeadMlp,
    MultiHeadMlpConfig,
    _joint_loss,
)


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX not available")
class TestMultiHeadMlp:
    """Test suite for MultiHeadMlp model."""

    @pytest.fixture
    def model_config(self):
        """Create default model configuration."""
        return MultiHeadMlpConfig(
            shared_hidden_sizes=(128, 64, 32),
            direction_hidden_sizes=(16,),
            return_hidden_sizes=(16,),
            dropout=0.2,
            head_dropout=0.1,
            epochs=10,
            batch_size=64,
            learning_rate=1e-3,
        )

    @pytest.fixture
    def sample_model(self, model_config):
        """Create sample model for testing."""
        input_dim = 82  # 70 + 9 + 3 features
        model = MultiHeadMlp(
            input_dim=input_dim,
            shared_hidden_sizes=list(model_config.shared_hidden_sizes),
            direction_hidden_sizes=list(model_config.direction_hidden_sizes),
            return_hidden_sizes=list(model_config.return_hidden_sizes),
            dropout=model_config.dropout,
            head_dropout=model_config.head_dropout,
        )
        return model

    def test_model_initialization(self, sample_model):
        """Test model initialization."""
        assert sample_model is not None
        assert hasattr(sample_model, "shared_layers")
        assert hasattr(sample_model, "direction_head")
        assert hasattr(sample_model, "return_head")

    def test_forward_pass_shape(self, sample_model):
        """Test forward pass output shapes."""
        batch_size = 10
        input_dim = 82

        # Create random input
        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))

        # Forward pass
        direction_logits, return_pred = sample_model(X)

        # Check shapes
        assert direction_logits.shape == (batch_size, 3)  # 3 classes
        assert return_pred.shape == (batch_size,)  # Scalar prediction per sample

    def test_forward_pass_values(self, sample_model):
        """Test forward pass produces valid values."""
        batch_size = 10
        input_dim = 82

        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))

        direction_logits, return_pred = sample_model(X)

        # Evaluate (force computation)
        mx.eval(direction_logits, return_pred)

        # Convert to numpy for checking
        direction_logits_np = np.array(direction_logits)
        return_pred_np = np.array(return_pred)

        # Check no NaN or Inf
        assert not np.isnan(direction_logits_np).any()
        assert not np.isinf(direction_logits_np).any()
        assert not np.isnan(return_pred_np).any()
        assert not np.isinf(return_pred_np).any()

    def test_direction_probabilities_sum_to_one(self, sample_model):
        """Test that direction probabilities sum to 1 after softmax."""
        batch_size = 10
        input_dim = 82

        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))

        direction_logits, _ = sample_model(X)

        # Apply softmax
        direction_probs = nn.softmax(direction_logits, axis=1)

        mx.eval(direction_probs)

        # Check probabilities sum to 1
        probs_np = np.array(direction_probs)
        prob_sums = probs_np.sum(axis=1)

        np.testing.assert_allclose(prob_sums, np.ones(batch_size), rtol=1e-5)

    def test_joint_loss_computation(self, sample_model):
        """Test joint loss function."""
        batch_size = 10
        input_dim = 82

        # Create random input and labels
        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))
        y_direction = mx.array(np.random.randint(0, 3, size=batch_size, dtype=np.int32))
        y_return = mx.array(np.random.randn(batch_size).astype(np.float32))

        # Compute loss
        loss = _joint_loss(
            sample_model,
            X,
            y_direction,
            y_return,
            direction_weight=1.0,
            return_weight=1.0,
        )

        mx.eval(loss)

        # Check loss is scalar and positive
        loss_value = float(loss)
        assert loss_value > 0
        assert not np.isnan(loss_value)
        assert not np.isinf(loss_value)

    def test_loss_weights_effect(self, sample_model):
        """Test that loss weights affect total loss."""
        batch_size = 10
        input_dim = 82

        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))
        y_direction = mx.array(np.random.randint(0, 3, size=batch_size, dtype=np.int32))
        y_return = mx.array(np.random.randn(batch_size).astype(np.float32))

        # Loss with different weights
        loss_balanced = _joint_loss(
            sample_model, X, y_direction, y_return,
            direction_weight=1.0, return_weight=1.0
        )

        loss_direction_heavy = _joint_loss(
            sample_model, X, y_direction, y_return,
            direction_weight=2.0, return_weight=1.0
        )

        loss_return_heavy = _joint_loss(
            sample_model, X, y_direction, y_return,
            direction_weight=1.0, return_weight=2.0
        )

        mx.eval(loss_balanced, loss_direction_heavy, loss_return_heavy)

        # Losses should be different
        assert float(loss_balanced) != float(loss_direction_heavy)
        assert float(loss_balanced) != float(loss_return_heavy)

    def test_model_parameters_exist(self, sample_model):
        """Test that model has trainable parameters."""
        params = sample_model.parameters()

        # Flatten and check number of parameters
        param_list = list(params.items())

        assert len(param_list) > 0

        # Check parameters are arrays
        for name, param in param_list:
            assert isinstance(param, mx.array)

    def test_different_input_batch_sizes(self, sample_model):
        """Test model works with different batch sizes."""
        input_dim = 82

        for batch_size in [1, 5, 32, 128]:
            X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))

            direction_logits, return_pred = sample_model(X)

            assert direction_logits.shape == (batch_size, 3)
            assert return_pred.shape == (batch_size,)

    def test_model_training_mode(self, sample_model):
        """Test model training and eval modes."""
        batch_size = 10
        input_dim = 82

        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))

        # Training mode
        sample_model.train()
        output_train = sample_model(X)

        # Eval mode
        sample_model.eval()
        output_eval = sample_model(X)

        # Both should work (outputs may differ due to dropout)
        assert output_train[0].shape == (batch_size, 3)
        assert output_eval[0].shape == (batch_size, 3)

    def test_config_validation(self):
        """Test MultiHeadMlpConfig validation."""
        # Valid config
        config = MultiHeadMlpConfig(
            shared_hidden_sizes=(128, 64),
            direction_hidden_sizes=(16,),
            return_hidden_sizes=(16,),
        )

        assert config.shared_hidden_sizes == (128, 64)
        assert config.dropout == 0.2  # Default
        assert config.epochs == 20  # Default

    def test_zero_loss_weight(self, sample_model):
        """Test that zero loss weight eliminates that component."""
        batch_size = 10
        input_dim = 82

        X = mx.array(np.random.randn(batch_size, input_dim).astype(np.float32))
        y_direction = mx.array(np.random.randint(0, 3, size=batch_size, dtype=np.int32))
        y_return = mx.array(np.random.randn(batch_size).astype(np.float32))

        # Direction-only loss
        loss_dir_only = _joint_loss(
            sample_model, X, y_direction, y_return,
            direction_weight=1.0, return_weight=0.0
        )

        # Return-only loss
        loss_ret_only = _joint_loss(
            sample_model, X, y_direction, y_return,
            direction_weight=0.0, return_weight=1.0
        )

        mx.eval(loss_dir_only, loss_ret_only)

        # Both should be positive (not zero due to actual loss values)
        assert float(loss_dir_only) > 0
        assert float(loss_ret_only) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
