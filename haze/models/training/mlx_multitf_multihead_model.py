"""
MLX Multi-Timeframe Multi-Head Model for Haze Trading System.

Implements a neural network architecture that:
1. Fuses information across multiple timeframes (1m to 3d)
2. Performs multi-task learning: direction + return prediction
3. Uses attention mechanism to learn timeframe importance weights

Architecture:
    Input: (batch, n_timeframes, n_features) 3D array
      ↓
    Multi-Head Attention (across timeframes)
      ↓
    Flatten & Shared Backbone (MLP)
      ↓
    Multi-Task Heads
      ├─ Direction Head → Softmax(3)
      └─ Return Head → Linear(1)

Author: Haze Trading System
Date: 2026-01-18
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except Exception as e:  # pragma: no cover
    raise ImportError(
        "MLX backend is required for multi-timeframe training. "
        "Install with `pip install mlx` (Apple Silicon / macOS)."
    ) from e


@dataclass(frozen=True)
class MultiTFMultiHeadConfig:
    """
    Configuration for Multi-Timeframe Multi-Head MLP model.

    Architecture parameters:
        n_timeframes: Number of timeframes to fuse (e.g., 6, 12)
        n_features: Number of features per timeframe (e.g., 50)
        attention_heads: Number of attention heads for timeframe fusion
        attention_dim: Dimension of attention mechanism
        shared_hidden_sizes: Hidden layer sizes for shared backbone
        direction_hidden_sizes: Hidden layer sizes for direction head
        return_hidden_sizes: Hidden layer sizes for return head
        shared_dropout: Dropout rate for shared layers
        head_dropout: Dropout rate for task-specific heads
        use_attention: Whether to use attention (True) or mean pooling (False)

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
    n_timeframes: int  # Must match data
    n_features: int  # Must match data
    attention_heads: int = 5
    attention_dim: int = 64
    shared_hidden_sizes: list[int] = (256, 128, 64)
    direction_hidden_sizes: list[int] = (32, 16)
    return_hidden_sizes: list[int] = (32, 16)
    shared_dropout: float = 0.3
    head_dropout: float = 0.2
    use_attention: bool = True

    # Training
    epochs: int = 50
    batch_size: int = 512
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    seed: int = 7
    train_frac: float = 0.7
    val_frac: float = 0.15
    patience: int = 10

    # Loss weights
    direction_loss_weight: float = 0.6
    return_loss_weight: float = 0.4


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism for fusing timeframe information.

    Learns importance weights across different timeframes, allowing the model
    to adaptively focus on the most relevant timeframes for prediction.
    """

    def __init__(self, n_features: int, n_heads: int, attention_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.attention_dim = attention_dim
        self.head_dim = attention_dim // n_heads

        if attention_dim % n_heads != 0:
            raise ValueError(f"attention_dim ({attention_dim}) must be divisible by n_heads ({n_heads})")

        # Query, Key, Value projections
        self.query = nn.Linear(n_features, attention_dim)
        self.key = nn.Linear(n_features, attention_dim)
        self.value = nn.Linear(n_features, attention_dim)

        # Output projection
        self.out_proj = nn.Linear(attention_dim, n_features)

    def __call__(self, x: mx.array) -> mx.array:
        """
        Forward pass of multi-head attention.

        Args:
            x: Input features (batch, n_timeframes, n_features)

        Returns:
            Attended features (batch, n_timeframes, n_features)
        """
        batch_size, n_timeframes, n_features = x.shape

        # Project to Q, K, V: (batch, n_timeframes, attention_dim)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Reshape to (batch, n_heads, n_timeframes, head_dim)
        Q = Q.reshape(batch_size, n_timeframes, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, n_timeframes, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, n_timeframes, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Scaled dot-product attention
        # Attention scores: (batch, n_heads, n_timeframes, n_timeframes)
        scale = mx.sqrt(mx.array(self.head_dim, dtype=mx.float32))
        scores = mx.matmul(Q, K.transpose(0, 1, 3, 2)) / scale
        attn_weights = mx.softmax(scores, axis=-1)

        # Apply attention to values: (batch, n_heads, n_timeframes, head_dim)
        attn_output = mx.matmul(attn_weights, V)

        # Reshape back: (batch, n_timeframes, attention_dim)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, n_timeframes, self.attention_dim)

        # Output projection: (batch, n_timeframes, n_features)
        output = self.out_proj(attn_output)

        return output


class MultiTFMultiHeadMLP(nn.Module):
    """
    Multi-Timeframe Multi-Head MLP with attention-based timeframe fusion.

    Forward pass returns:
        (direction_logits, return_pred)
        - direction_logits: (batch, 3) unnormalized scores
        - return_pred: (batch,) scalar predictions
    """

    def __init__(
        self,
        n_timeframes: int,
        n_features: int,
        attention_heads: int,
        attention_dim: int,
        shared_hidden_sizes: list[int],
        direction_hidden_sizes: list[int],
        return_hidden_sizes: list[int],
        shared_dropout: float,
        head_dropout: float,
        use_attention: bool,
    ):
        super().__init__()

        self.n_timeframes = n_timeframes
        self.n_features = n_features
        self.use_attention = use_attention

        # Timeframe Fusion Layer
        if use_attention:
            self.attention = MultiHeadAttention(n_features, attention_heads, attention_dim)
            # After attention, we'll mean pool across timeframes
            fusion_output_dim = n_features
        else:
            # Simple mean pooling (no parameters)
            self.attention = None
            fusion_output_dim = n_features

        # Shared Backbone
        self.shared_layers = self._build_backbone(
            fusion_output_dim, list(shared_hidden_sizes), shared_dropout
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
            x: Input features (batch, n_timeframes, n_features)

        Returns:
            (direction_logits, return_pred)
            - direction_logits: (batch, 3) unnormalized scores
            - return_pred: (batch,) scalar predictions
        """
        # Input shape: (batch, n_timeframes, n_features)
        batch_size = x.shape[0]

        # Timeframe Fusion
        if self.use_attention:
            # Apply multi-head attention
            attended = self.attention(x)  # (batch, n_timeframes, n_features)
            # Mean pooling across timeframes
            fused = mx.mean(attended, axis=1)  # (batch, n_features)
        else:
            # Simple mean pooling across timeframes
            fused = mx.mean(x, axis=1)  # (batch, n_features)

        # Shared feature extraction
        shared_features = self.shared_layers(fused)  # (batch, hidden_dim)

        # Task-specific heads
        direction_logits = self.direction_head(shared_features)  # (batch, 3)
        return_pred = self.return_head(shared_features).squeeze(-1)  # (batch,)

        return direction_logits, return_pred


__all__ = [
    "MultiTFMultiHeadConfig",
    "MultiHeadAttention",
    "MultiTFMultiHeadMLP",
]
