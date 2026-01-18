"""
MLX Multi-Timeframe HazeAI模型训练脚本

本脚本实现完整的多时间框架多任务学习流程:
1. 加载3D数据: (n_samples, n_timeframes, n_features)
2. 多任务学习: 方向分类 + 收益率回归
3. Attention融合: 学习时间框架重要性权重
4. 特征选择: 基于梯度重要性分析

训练流程:
1. 数据加载与预处理
2. 训练基线模型 (所有特征)
3. 特征重要性分析 (可选)
4. 重新训练 (Top-K特征, 可选)
5. 模型评估与保存

Author: Haze Trading System
Date: 2026-01-18
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

# === Haze模块导入 ===
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.models.training.mlx_multitf_multihead_model import MultiTFMultiHeadConfig
from haze.models.training.mlx_multitf_multihead_trainer import train_multitf_multihead_mlp
from haze.models.training.dataset import MultiHeadDataset

# === 配置日志 ===
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """解析命令行参数."""
    parser = argparse.ArgumentParser(description='MLX Multi-Timeframe HazeAI模型训练')

    # 数据参数
    parser.add_argument(
        '--pairs',
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表',
    )
    parser.add_argument(
        '--timeframes',
        nargs='+',
        default=['1m', '5m', '15m', '1h', '4h', '1d'],
        help='时间框架列表',
    )
    parser.add_argument(
        '--datadir',
        type=str,
        default='user_data/data/binance',
        help='数据目录路径 (不含/futures后缀)',
    )
    parser.add_argument(
        '--start-date',
        type=str,
        default='20200101',
        help='开始日期 (YYYYMMDD)',
    )
    parser.add_argument(
        '--end-date',
        type=str,
        default='20260118',
        help='结束日期 (YYYYMMDD)',
    )

    # 模型参数
    parser.add_argument(
        '--attention-heads',
        type=int,
        default=5,
        help='Attention头数',
    )
    parser.add_argument(
        '--attention-dim',
        type=int,
        default=64,
        help='Attention维度',
    )
    parser.add_argument(
        '--shared-hidden',
        nargs='+',
        type=int,
        default=[256, 128, 64],
        help='共享层隐藏单元数',
    )
    parser.add_argument(
        '--direction-hidden',
        nargs='+',
        type=int,
        default=[32, 16],
        help='方向头隐藏单元数',
    )
    parser.add_argument(
        '--return-hidden',
        nargs='+',
        type=int,
        default=[32, 16],
        help='收益率头隐藏单元数',
    )
    parser.add_argument(
        '--shared-dropout',
        type=float,
        default=0.3,
        help='共享层Dropout率',
    )
    parser.add_argument(
        '--head-dropout',
        type=float,
        default=0.2,
        help='任务头Dropout率',
    )
    parser.add_argument(
        '--no-attention',
        action='store_true',
        help='不使用Attention (使用mean pooling)',
    )

    # 训练参数
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='最大训练轮数',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=512,
        help='批大小',
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=5e-4,
        help='学习率',
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-4,
        help='L2正则化系数',
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=10,
        help='早停耐心度',
    )
    parser.add_argument(
        '--direction-weight',
        type=float,
        default=0.6,
        help='方向损失权重',
    )
    parser.add_argument(
        '--return-weight',
        type=float,
        default=0.4,
        help='收益率损失权重',
    )

    # 输出参数
    parser.add_argument(
        '--output-dir',
        type=str,
        default='haze_models/hazeai_multitf',
        help='模型输出目录',
    )

    # 标签参数
    parser.add_argument(
        '--horizon',
        type=str,
        default='3h',
        help='预测时间范围 (e.g., 3h, 30m, 36c)',
    )
    parser.add_argument(
        '--direction-threshold',
        type=float,
        default=0.001,
        help='方向分类阈值 (0.001 = 0.1%)',
    )

    return parser.parse_args()


def build_3d_dataset(args) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    构建3D数据集: (n_samples, n_timeframes, n_features)

    Returns:
        (X, y_direction, y_return, metadata)
    """
    logger.info("="*80)
    logger.info("阶段1: 加载多时间框架数据")
    logger.info("="*80)

    loader = MultiTimeframeDataLoader()
    dataset = loader.build_multi_tf_dataset(
        pairs=args.pairs,
        timeframes=args.timeframes,
        datadir=Path(args.datadir),
        start_date=args.start_date,
        end_date=args.end_date,
    )

    X = dataset['X']
    timestamps = dataset['timestamps']
    pair_labels = dataset['pairs']  # List of pair names for each sample
    feature_names = dataset['feature_names']

    # Get unique pairs
    unique_pairs = sorted(list(set(pair_labels)))

    logger.info(f"  数据集形状: {X.shape}")
    logger.info(f"  时间戳范围: {len(timestamps):,} 条记录")
    logger.info(f"  交易对: {unique_pairs}")
    logger.info(f"  时间框架: {args.timeframes}")
    logger.info(f"  特征数/时间框架: {len(feature_names)}")

    # 生成标签
    logger.info(f"\n生成标签 (horizon={args.horizon}, threshold={args.direction_threshold})")

    # 使用第一个时间框架的close价格生成标签
    # (假设所有时间框架已经对齐到相同的时间索引)
    import pandas as pd

    # 找到close特征的索引
    close_idx = feature_names.index('close') if 'close' in feature_names else 0

    # 使用1h时间框架 (索引3) 的close价格
    tf_1h_idx = args.timeframes.index('1h') if '1h' in args.timeframes else 0
    close_series = X[:, tf_1h_idx, close_idx]

    df_labels = pd.DataFrame({
        'close': close_series,
    }, index=timestamps)

    # 解析horizon到candles
    from haze.data.multi_timeframe_loader import parse_horizon_to_candles
    horizon_candles = parse_horizon_to_candles(args.horizon, base_timeframe='1h')

    # 生成方向和收益率标签
    future_return = (
        df_labels['close'].shift(-horizon_candles) / df_labels['close'] - 1.0
    )

    # 方向标签: 0=下跌, 1=中性, 2=上涨
    threshold = args.direction_threshold
    direction = np.full(len(df_labels), -1, dtype=np.int64)
    direction[future_return > threshold] = 2  # 上涨
    direction[future_return < -threshold] = 0  # 下跌
    direction[(future_return >= -threshold) & (future_return <= threshold)] = 1  # 中性
    direction[future_return.isna()] = -1  # 无效

    y_direction = direction
    y_return = future_return.to_numpy(dtype=np.float32)

    # 过滤有效样本
    valid = (y_direction >= 0) & np.isfinite(y_return)
    X = X[valid]
    y_direction = y_direction[valid]
    y_return = y_return[valid]
    timestamps_valid = timestamps[valid]

    # row_pairs: 每个样本的pair标识（使用pair_labels的有效子集）
    row_pairs = np.array(pair_labels)[valid]

    logger.info(f"  有效样本: {len(X):,}")
    logger.info(f"  方向分布: 下跌={np.sum(y_direction==0):,}, 中性={np.sum(y_direction==1):,}, 上涨={np.sum(y_direction==2):,}")
    logger.info(f"  收益率: 均值={np.nanmean(y_return):.4f}, 标准差={np.nanstd(y_return):.4f}")

    metadata = {
        'feature_names': feature_names,
        'timeframes': args.timeframes,
        'pairs': unique_pairs,  # Unique pair list
        'timestamps': timestamps_valid,
        'row_pairs': row_pairs,  # Per-sample pair labels
        'horizon': args.horizon,
        'horizon_candles': horizon_candles,
        'direction_threshold': args.direction_threshold,
    }

    return X, y_direction, y_return, metadata


def main():
    """主训练流程."""
    args = parse_args()

    logger.info(f"\n{'='*80}")
    logger.info(f"MLX Multi-Timeframe HazeAI训练脚本")
    logger.info(f"{'='*80}")
    logger.info(f"  交易对: {args.pairs}")
    logger.info(f"  时间框架: {args.timeframes}")
    logger.info(f"  数据目录: {args.datadir}")
    logger.info(f"  输出目录: {args.output_dir}")
    logger.info(f"{'='*80}\n")

    # ========================================
    # 阶段1: 加载数据
    # ========================================
    X, y_direction, y_return, metadata = build_3d_dataset(args)

    n_samples, n_timeframes, n_features = X.shape

    # 创建MultiHeadDataset对象
    dataset = MultiHeadDataset(
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        feature_names=metadata['feature_names'],
        direction_label=f"future_direction_{args.horizon}",
        return_label=f"future_return_{args.horizon}",
        timeframe='1h',  # 基准时间框架
        horizon_candles=metadata['horizon_candles'],
        pairs=metadata['pairs'],
        row_pairs=metadata['row_pairs'],
        row_dates=metadata['timestamps'],
        direction_threshold=metadata['direction_threshold'],
    )

    # ========================================
    # 阶段2: 配置模型
    # ========================================
    logger.info(f"\n{'='*80}")
    logger.info(f"阶段2: 配置模型")
    logger.info(f"{'='*80}")

    config = MultiTFMultiHeadConfig(
        n_timeframes=n_timeframes,
        n_features=n_features,
        attention_heads=args.attention_heads,
        attention_dim=args.attention_dim,
        shared_hidden_sizes=args.shared_hidden,
        direction_hidden_sizes=args.direction_hidden,
        return_hidden_sizes=args.return_hidden,
        shared_dropout=args.shared_dropout,
        head_dropout=args.head_dropout,
        use_attention=not args.no_attention,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        direction_loss_weight=args.direction_weight,
        return_loss_weight=args.return_weight,
    )

    logger.info(f"  模型配置:")
    logger.info(f"    - 输入: ({n_samples}, {n_timeframes}, {n_features})")
    logger.info(f"    - Attention头数: {config.attention_heads}")
    logger.info(f"    - 共享层: {config.shared_hidden_sizes}")
    logger.info(f"    - 方向头: {config.direction_hidden_sizes}")
    logger.info(f"    - 收益率头: {config.return_hidden_sizes}")
    logger.info(f"    - Dropout: 共享={config.shared_dropout}, 头={config.head_dropout}")
    logger.info(f"    - 使用Attention: {config.use_attention}")
    logger.info(f"  训练配置:")
    logger.info(f"    - Epochs: {config.epochs} (patience={config.patience})")
    logger.info(f"    - Batch size: {config.batch_size}")
    logger.info(f"    - Learning rate: {config.learning_rate}")
    logger.info(f"    - Weight decay: {config.weight_decay}")
    logger.info(f"    - 损失权重: 方向={config.direction_loss_weight}, 收益率={config.return_loss_weight}")
    logger.info(f"{'='*80}\n")

    # ========================================
    # 阶段3: 训练模型
    # ========================================
    output_dir = Path(args.output_dir)

    metadata_result = train_multitf_multihead_mlp(
        dataset=dataset,
        timeframes=args.timeframes,
        config=config,
        output_dir=output_dir,
    )

    # ========================================
    # 阶段4: 总结
    # ========================================
    logger.info(f"\n{'='*80}")
    logger.info(f"训练完成!")
    logger.info(f"{'='*80}")
    logger.info(f"  模型路径: {output_dir}")
    logger.info(f"  训练集大小: {metadata_result.train_size:,}")
    logger.info(f"  验证集大小: {metadata_result.val_size:,}")
    logger.info(f"  测试集大小: {metadata_result.test_size:,}")
    logger.info(f"\n  方向预测性能:")
    logger.info(f"    - 训练准确率: {metadata_result.metrics['direction']['train_acc']:.2%}")
    logger.info(f"    - 验证准确率: {metadata_result.metrics['direction']['val_acc']:.2%}")
    if 'test_acc' in metadata_result.metrics['direction']:
        logger.info(f"    - 测试准确率: {metadata_result.metrics['direction']['test_acc']:.2%}")
    logger.info(f"\n  收益率预测性能:")
    logger.info(f"    - 训练MAE: {metadata_result.metrics['return']['train_mae']:.4f}")
    logger.info(f"    - 验证MAE: {metadata_result.metrics['return']['val_mae']:.4f}")
    if 'test_mae' in metadata_result.metrics['return']:
        logger.info(f"    - 测试MAE: {metadata_result.metrics['return']['test_mae']:.4f}")
    logger.info(f"{'='*80}\n")

    logger.info(f"✓ 所有阶段完成!")


if __name__ == '__main__':
    main()
