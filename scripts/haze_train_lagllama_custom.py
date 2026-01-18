"""
自定义 Lag-Llama MLX 训练脚本

该脚本实现了完整的训练循环，包括：
- JSONL 数据加载
- 自定义训练循环（不使用 mlx_lm）
- 多任务损失（分类 + 回归）
- 验证集评估
- 模型保存和版本管理

作者: HazeTrade Team
日期: 2026-01-18
"""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from pathlib import Path
from datetime import datetime
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
import argparse
from tqdm import tqdm

# 导入自定义模型
import sys
sys.path.append(str(Path(__file__).parent.parent))
from haze.models.lag_llama_mlx import CustomLagLlama, MultiTaskLoss


class JSONLDataLoader:
    """
    JSONL 数据加载器

    支持加载 JSONL 格式的训练数据，并提供批次迭代功能。
    """
    def __init__(
        self,
        jsonl_path: str,
        batch_size: int = 8,
        shuffle: bool = True,
        seq_len: int = 1  # 序列长度（当前使用单点预测）
    ):
        self.jsonl_path = jsonl_path
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seq_len = seq_len

        # 加载数据
        self.data = self._load_data()
        self.num_samples = len(self.data)

        print(f"✅ 加载 {self.num_samples} 条样本 from {jsonl_path}")

    def _load_data(self) -> List[Dict]:
        """加载 JSONL 文件"""
        data = []
        with open(self.jsonl_path, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line.strip())
                    data.append(record)
                except json.JSONDecodeError:
                    continue
        return data

    def __len__(self) -> int:
        """返回批次数量"""
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """批次迭代器"""
        indices = np.arange(self.num_samples)

        if self.shuffle:
            np.random.shuffle(indices)

        for start_idx in range(0, self.num_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.num_samples)
            batch_indices = indices[start_idx:end_idx]

            # 准备批次数据
            batch_features = []
            batch_dir = []
            batch_ret = []

            for idx in batch_indices:
                sample = self.data[idx]

                # 特征（扩展为序列）
                features = np.array(sample['input_features'], dtype=np.float32)
                # 复制为序列（当前使用单点，未来可扩展为多点）
                features_seq = np.tile(features, (self.seq_len, 1))
                batch_features.append(features_seq)

                # 标签
                # 方向：-1 → 0, 0 → 1, 1 → 2（转换为 [0, 1, 2]）
                direction = sample['target_direction'] + 1
                batch_dir.append(direction)

                # 回报
                batch_ret.append([sample['target_return']])

            # 转换为 MLX 数组
            x = mx.array(np.array(batch_features, dtype=np.float32))
            target_dir = mx.array(np.array(batch_dir, dtype=np.int32))
            target_ret = mx.array(np.array(batch_ret, dtype=np.float32))

            yield x, target_dir, target_ret


def evaluate_model(
    model: CustomLagLlama,
    data_loader: JSONLDataLoader,
    loss_fn: MultiTaskLoss
) -> Tuple[float, float, float, float]:
    """
    评估模型

    参数:
        model: 模型实例
        data_loader: 数据加载器
        loss_fn: 损失函数

    返回:
        avg_loss: 平均总损失
        avg_dir_loss: 平均方向损失
        avg_ret_loss: 平均回报损失
        dir_accuracy: 方向预测准确率
    """
    total_loss = 0.0
    total_dir_loss = 0.0
    total_ret_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x_batch, target_dir, target_ret in data_loader:
        # 前向传播
        dir_probs, ret_value = model(x_batch)

        # 计算损失
        loss, dir_loss, ret_loss = loss_fn(dir_probs, ret_value, target_dir, target_ret)

        # 累计损失
        total_loss += loss.item()
        total_dir_loss += dir_loss.item()
        total_ret_loss += ret_loss.item()

        # 计算准确率
        pred_dir = mx.argmax(dir_probs, axis=-1)
        correct = mx.sum(pred_dir == target_dir).item()
        total_correct += correct
        total_samples += len(target_dir)

    # 计算平均值
    num_batches = len(data_loader)
    avg_loss = total_loss / num_batches
    avg_dir_loss = total_dir_loss / num_batches
    avg_ret_loss = total_ret_loss / num_batches
    dir_accuracy = total_correct / total_samples

    return avg_loss, avg_dir_loss, avg_ret_loss, dir_accuracy


def train_custom_lagllama(
    train_jsonl: str = './data/jsonl/crypto_training.jsonl',
    val_jsonl: Optional[str] = None,
    output_dir: str = './adapters',
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    num_epochs: int = 10,
    save_interval: int = 2,
    hidden_size: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    test_mode: bool = False,
    max_samples: Optional[int] = None
):
    """
    训练自定义 Lag-Llama 模型

    参数:
        train_jsonl: 训练数据路径
        val_jsonl: 验证数据路径（可选）
        output_dir: 输出目录
        batch_size: 批次大小
        learning_rate: 学习率
        num_epochs: 训练轮数
        save_interval: 保存间隔（每 N 个 epoch）
        hidden_size: 隐藏层维度
        num_layers: Transformer 层数
        num_heads: 注意力头数
        test_mode: 测试模式（使用少量数据）
        max_samples: 最大样本数（用于调试）
    """
    print("=" * 80)
    print("🚀 开始训练 CustomLagLlama 模型")
    print("=" * 80)

    # 1. 初始化模型
    print(f"\n📦 初始化模型...")
    model = CustomLagLlama(
        input_features=12,  # 时间戳 + 币种 + 10个pySFG指标
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads
    )

    num_params = model.get_num_params()
    print(f"   ✅ 模型参数数量: {num_params:,}")

    # 2. 加载数据
    print(f"\n📊 加载训练数据...")
    train_loader = JSONLDataLoader(
        jsonl_path=train_jsonl,
        batch_size=batch_size,
        shuffle=True
    )

    # 测试模式：限制样本数
    if test_mode:
        train_loader.data = train_loader.data[:100]
        train_loader.num_samples = len(train_loader.data)
        print(f"   ⚠️  测试模式：仅使用 {train_loader.num_samples} 条样本")

    if max_samples:
        train_loader.data = train_loader.data[:max_samples]
        train_loader.num_samples = len(train_loader.data)
        print(f"   ⚠️  限制样本数：{train_loader.num_samples}")

    # 验证集（可选）
    val_loader = None
    if val_jsonl and Path(val_jsonl).exists():
        print(f"📊 加载验证数据...")
        val_loader = JSONLDataLoader(
            jsonl_path=val_jsonl,
            batch_size=batch_size,
            shuffle=False
        )
        if test_mode:
            val_loader.data = val_loader.data[:50]
            val_loader.num_samples = len(val_loader.data)

    # 3. 优化器和损失函数
    print(f"\n⚙️  配置优化器...")
    optimizer = optim.Adam(learning_rate=learning_rate)
    loss_fn = MultiTaskLoss(ce_weight=0.6, mse_weight=0.4)

    print(f"   学习率: {learning_rate}")
    print(f"   批次大小: {batch_size}")
    print(f"   训练轮数: {num_epochs}")

    # 4. 训练循环
    print(f"\n🔄 开始训练...")
    print("=" * 80)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0.0
        epoch_dir_loss = 0.0
        epoch_ret_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{num_epochs}",
            leave=False
        )

        for x_batch, target_dir, target_ret in progress_bar:
            # 前向传播
            def loss_func(model):
                dir_probs, ret_value = model(x_batch)
                loss, dir_loss, ret_loss = loss_fn(
                    dir_probs, ret_value, target_dir, target_ret
                )
                return loss, (dir_loss, ret_loss)

            # 计算损失和梯度
            (loss_value, (dir_loss_value, ret_loss_value)), grads = nn.value_and_grad(
                model, loss_func
            )(model)

            # 更新参数
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            # 累计损失
            epoch_loss += loss_value.item()
            epoch_dir_loss += dir_loss_value.item()
            epoch_ret_loss += ret_loss_value.item()

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss_value.item():.4f}',
                'dir': f'{dir_loss_value.item():.4f}',
                'ret': f'{ret_loss_value.item():.4f}'
            })

        # 计算平均损失
        num_batches = len(train_loader)
        avg_loss = epoch_loss / num_batches
        avg_dir_loss = epoch_dir_loss / num_batches
        avg_ret_loss = epoch_ret_loss / num_batches

        # 验证阶段
        val_info = ""
        if val_loader:
            model.eval()
            val_loss, val_dir_loss, val_ret_loss, val_accuracy = evaluate_model(
                model, val_loader, loss_fn
            )
            val_info = f" | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2%}"

            # 保存最佳模型
            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                best_epoch = epoch + 1

        # 打印训练进度
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {avg_loss:.4f} (Dir: {avg_dir_loss:.4f}, Ret: {avg_ret_loss:.4f}){val_info}")

        # 定期保存模型
        if (epoch + 1) % save_interval == 0 or (epoch + 1) == num_epochs:
            adapter_path = Path(output_dir) / f"crypto_lagllama_epoch{epoch+1}_{datetime.now().strftime('%Y%m%d')}"
            adapter_path.mkdir(parents=True, exist_ok=True)

            # 保存模型权重
            weights_path = adapter_path / "model.npz"
            mx.savez(str(weights_path), **model.parameters())

            # 保存配置
            config = {
                'input_features': 12,
                'hidden_size': hidden_size,
                'num_layers': num_layers,
                'num_heads': num_heads,
                'epoch': epoch + 1,
                'train_loss': avg_loss,
                'learning_rate': learning_rate,
                'batch_size': batch_size,
                'num_params': num_params
            }

            if val_loader:
                config['val_loss'] = val_loss
                config['val_accuracy'] = val_accuracy
                config['val_dir_loss'] = val_dir_loss
                config['val_ret_loss'] = val_ret_loss

            config_path = adapter_path / "config.json"
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)

            print(f"  ✅ 模型已保存: {adapter_path}")

    # 5. 保存最终模型
    final_adapter_path = Path(output_dir) / f"crypto_lagllama_final_{datetime.now().strftime('%Y%m%d')}"
    final_adapter_path.mkdir(parents=True, exist_ok=True)

    # 保存权重
    final_weights_path = final_adapter_path / "model.npz"
    mx.savez(str(final_weights_path), **model.parameters())

    # 保存最终配置
    final_config = {
        'input_features': 12,
        'hidden_size': hidden_size,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'num_epochs': num_epochs,
        'final_train_loss': avg_loss,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'num_params': num_params,
        'best_epoch': best_epoch,
        'best_val_accuracy': best_val_acc
    }

    if val_loader:
        final_config['final_val_loss'] = val_loss
        final_config['final_val_accuracy'] = val_accuracy

    final_config_path = final_adapter_path / "config.json"
    with open(final_config_path, 'w') as f:
        json.dump(final_config, f, indent=2)

    print("\n" + "=" * 80)
    print("🎉 训练完成！")
    print("=" * 80)
    print(f"📦 最终模型保存在: {final_adapter_path}")
    if val_loader:
        print(f"📊 最佳验证准确率: {best_val_acc:.2%} (Epoch {best_epoch})")
    print("=" * 80)

    return str(final_adapter_path)


def main():
    parser = argparse.ArgumentParser(description="训练自定义 Lag-Llama 模型")

    parser.add_argument(
        '--train-jsonl',
        type=str,
        default='./data/jsonl/crypto_training.jsonl',
        help='训练数据 JSONL 文件路径'
    )
    parser.add_argument(
        '--val-jsonl',
        type=str,
        default=None,
        help='验证数据 JSONL 文件路径（可选）'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./adapters',
        help='模型输出目录'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='批次大小'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-4,
        help='学习率'
    )
    parser.add_argument(
        '--num-epochs',
        type=int,
        default=10,
        help='训练轮数'
    )
    parser.add_argument(
        '--save-interval',
        type=int,
        default=2,
        help='保存间隔（每 N 个 epoch）'
    )
    parser.add_argument(
        '--hidden-size',
        type=int,
        default=256,
        help='隐藏层维度'
    )
    parser.add_argument(
        '--num-layers',
        type=int,
        default=4,
        help='Transformer 层数'
    )
    parser.add_argument(
        '--num-heads',
        type=int,
        default=4,
        help='注意力头数'
    )
    parser.add_argument(
        '--test-mode',
        action='store_true',
        help='测试模式（使用少量数据）'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='最大样本数（用于调试）'
    )

    args = parser.parse_args()

    # 检查训练数据是否存在
    if not Path(args.train_jsonl).exists():
        print(f"❌ 错误: 训练数据不存在 {args.train_jsonl}")
        print(f"\n请先运行: python scripts/generate_jsonl_data.py")
        return

    # 开始训练
    adapter_path = train_custom_lagllama(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        save_interval=args.save_interval,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        test_mode=args.test_mode,
        max_samples=args.max_samples
    )


if __name__ == "__main__":
    main()
