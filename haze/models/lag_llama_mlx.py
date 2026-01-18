"""
自定义 Lag-Llama MLX 模型类

该模块实现了适用于 Apple Silicon 的 Lag-Llama 时序预测模型。
由于 mlx-lm 不支持 lag-llama 架构，我们使用自定义 nn.Module 类实现。

核心组件：
- LagEncoder: 处理时序 lag 特征
- CustomLagLlama: 主模型类，支持多任务输出（方向分类 + 回报回归）

作者: HazeTrade Team
日期: 2026-01-18
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Tuple, Optional


class LagEncoder(nn.Module):
    """
    处理时序 lag 特征的编码器

    该编码器将输入的时序特征通过累积求和的方式生成 lag 特征，
    然后通过线性层和层归一化进行编码。

    参数:
        input_size (int): 输入特征维度
        hidden_size (int): 隐藏层维度
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def __call__(self, x):
        """
        前向传播

        参数:
            x: 输入张量，形状为 [batch, seq_len, features]

        返回:
            编码后的特征，形状为 [batch, seq_len, hidden_size]
        """
        # 简单的 lag 累计（沿着序列维度累积求和）
        # 这模拟了 Lag-Llama 的 lag 特征计算
        lag_features = mx.cumsum(x, axis=1)

        # 通过线性层和归一化
        out = self.linear(lag_features)
        out = self.norm(out)

        return out


class CustomLagLlama(nn.Module):
    """
    自定义 Lag-Llama 模型，支持多任务输出

    该模型结合了 Transformer 编码器和 Lag 特征处理，用于加密货币时序预测。
    输出包括：
    1. 方向预测（多/中性/空 三分类）
    2. 回报预测（连续值回归）

    参数:
        input_features (int): 输入特征数量（默认 12: 时间戳 + 币种 + 10个pySFG指标）
        hidden_size (int): 隐藏层维度（默认 256）
        num_layers (int): Transformer 层数（默认 4）
        num_heads (int): 注意力头数（默认 4）
        dropout (float): Dropout 概率（默认 0.1）
    """
    def __init__(
        self,
        input_features: int = 12,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_features = input_features
        self.hidden_size = hidden_size

        # 1. 输入嵌入层
        self.embedding = nn.Linear(input_features, hidden_size)

        # 2. Lag 特征编码器
        self.lag_encoder = LagEncoder(hidden_size, hidden_size)

        # 3. Transformer 编码器
        # 注意：MLX 的 TransformerEncoder 需要手动构建
        # 我们使用多个 TransformerEncoderLayer 叠加
        self.transformer_layers = [
            nn.TransformerEncoderLayer(
                dims=hidden_size,
                num_heads=num_heads,
                mlp_dims=hidden_size * 4,  # 标准的 4x 扩展
                dropout=dropout
            )
            for _ in range(num_layers)
        ]

        # 4. 层归一化
        self.final_norm = nn.LayerNorm(hidden_size)

        # 5. 多任务输出头
        # 分类头：输出 3 个类别（做多=0, 中性=1, 做空=2）
        self.classification_head = nn.Linear(hidden_size, 3)

        # 回归头：输出单个连续值（预期回报百分比）
        self.regression_head = nn.Linear(hidden_size, 1)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None
    ) -> Tuple[mx.array, mx.array]:
        """
        前向传播

        参数:
            x: 输入特征张量，形状为 [batch, seq_len, features]
            mask: 可选的注意力掩码，形状为 [batch, seq_len]

        返回:
            dir_probs: 方向预测概率，形状为 [batch, 3]
            return_value: 回报预测值，形状为 [batch, 1]
        """
        # 1. 输入嵌入
        emb = self.embedding(x)  # [batch, seq_len, hidden_size]

        # 2. Lag 编码
        lag_out = self.lag_encoder(emb)  # [batch, seq_len, hidden_size]

        # 3. 通过 Transformer 编码器
        trans_out = lag_out
        for layer in self.transformer_layers:
            trans_out = layer(trans_out, mask=mask)

        # 4. 最终归一化
        trans_out = self.final_norm(trans_out)

        # 5. 序列池化（平均池化）
        # 使用平均池化获取整个序列的表示
        mean_pool = mx.mean(trans_out, axis=1)  # [batch, hidden_size]

        # 6. 多任务输出
        # 方向分类
        dir_logits = self.classification_head(mean_pool)  # [batch, 3]
        dir_probs = mx.softmax(dir_logits, axis=-1)  # 应用 softmax 获取概率

        # 回报回归
        return_value = self.regression_head(mean_pool)  # [batch, 1]

        return dir_probs, return_value

    def get_num_params(self) -> int:
        """
        计算模型参数数量

        返回:
            总参数数量
        """
        total = 0

        def count_params(params):
            """递归计算参数数量"""
            count = 0
            if isinstance(params, dict):
                for key, value in params.items():
                    count += count_params(value)
            elif isinstance(params, list):
                for item in params:
                    count += count_params(item)
            elif hasattr(params, 'size'):
                count += params.size
            return count

        return count_params(self.parameters())


class MultiTaskLoss:
    """
    多任务损失函数

    结合分类损失（交叉熵）和回归损失（MSE），支持加权组合。

    参数:
        ce_weight (float): 分类损失权重（默认 0.6）
        mse_weight (float): 回归损失权重（默认 0.4）
    """
    def __init__(self, ce_weight: float = 0.6, mse_weight: float = 0.4):
        self.ce_weight = ce_weight
        self.mse_weight = mse_weight

    def __call__(
        self,
        pred_dir: mx.array,
        pred_ret: mx.array,
        target_dir: mx.array,
        target_ret: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """
        计算多任务损失

        参数:
            pred_dir: 预测的方向概率，形状为 [batch, 3]
            pred_ret: 预测的回报值，形状为 [batch, 1]
            target_dir: 目标方向标签，形状为 [batch]（值为 0/1/2）
            target_ret: 目标回报值，形状为 [batch, 1]

        返回:
            total_loss: 总损失
            loss_dir: 方向分类损失
            loss_ret: 回报回归损失
        """
        # 方向分类损失（交叉熵）
        loss_dir = nn.losses.cross_entropy(pred_dir, target_dir, reduction='mean')

        # 回报回归损失（MSE）
        loss_ret = nn.losses.mse_loss(pred_ret, target_ret, reduction='mean')

        # 加权组合
        total_loss = self.ce_weight * loss_dir + self.mse_weight * loss_ret

        return total_loss, loss_dir, loss_ret


def create_model(
    input_features: int = 12,
    hidden_size: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    dropout: float = 0.1
) -> CustomLagLlama:
    """
    创建 CustomLagLlama 模型的工厂函数

    参数:
        input_features: 输入特征数量
        hidden_size: 隐藏层维度
        num_layers: Transformer 层数
        num_heads: 注意力头数
        dropout: Dropout 概率

    返回:
        初始化的 CustomLagLlama 模型
    """
    model = CustomLagLlama(
        input_features=input_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout
    )

    return model


if __name__ == "__main__":
    # 测试模型初始化和前向传播
    print("=" * 60)
    print("测试 CustomLagLlama 模型")
    print("=" * 60)

    # 创建模型
    model = create_model(
        input_features=12,
        hidden_size=256,
        num_layers=4,
        num_heads=4
    )

    print(f"\n✅ 模型创建成功")
    print(f"   参数数量: {model.get_num_params():,}")

    # 创建测试输入
    batch_size = 2
    seq_len = 10
    features = 12  # 更新为12个特征

    x_test = mx.random.normal((batch_size, seq_len, features))
    print(f"\n📊 测试输入形状: {x_test.shape}")

    # 前向传播
    dir_probs, ret_value = model(x_test)

    print(f"\n✅ 前向传播成功")
    print(f"   方向概率形状: {dir_probs.shape} (期望: [{batch_size}, 3])")
    print(f"   回报值形状: {ret_value.shape} (期望: [{batch_size}, 1])")

    print(f"\n📈 示例输出:")
    print(f"   方向概率: {dir_probs[0]}")
    print(f"   回报预测: {ret_value[0].item():.4f}")

    # 测试损失函数
    loss_fn = MultiTaskLoss()

    # 创建模拟目标
    target_dir = mx.array([1, 0])  # [中性, 做多]
    target_ret = mx.array([[0.015], [-0.008]])

    total_loss, dir_loss, ret_loss = loss_fn(dir_probs, ret_value, target_dir, target_ret)

    print(f"\n💡 损失函数测试:")
    print(f"   总损失: {total_loss.item():.4f}")
    print(f"   方向损失: {dir_loss.item():.4f}")
    print(f"   回报损失: {ret_loss.item():.4f}")

    print("\n" + "=" * 60)
    print("✅ 所有测试通过！")
    print("=" * 60)
