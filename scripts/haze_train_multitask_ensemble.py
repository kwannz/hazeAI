#!/usr/bin/env python3
"""
📘 Haze 多时间框架多任务 Ensemble 训练脚本
====================================================================

功能：
1. 加载多时间框架数据（1m ~ 3d，共12个时间框架）
2. 构建多任务标签（方向分类 + 收益率回归）
3. 训练 PyTorch 多任务 Ensemble 模型（使用 Attention 机制）
4. 支持 CPU/CUDA/MPS 自动检测与回退
5. Early Stopping + 模型保存

使用方法：
    # 基础训练（默认12个时间框架）
    python scripts/train_multitask_ensemble.py \\
        --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \\
        --epochs 100 --batch-size 512

    # 自定义时间框架（仅使用6个）
    python scripts/train_multitask_ensemble.py \\
        --timeframes 5m 15m 1h 4h 1d 3d \\
        --alpha 0.7 --beta 0.3  # 更重视分类任务

    # GPU 训练（自动检测 CUDA/MPS）
    python scripts/train_multitask_ensemble.py \\
        --device auto \\
        --batch-size 1024 \\
        --epochs 200

作者：Claude Code
版本：v3.0-multitask-ensemble
日期：2026-01-17
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# 禁用不必要的警告
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# 导入 Haze 模块
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader, generate_multi_tf_labels
from haze.models.pytorch_multitask import (
    MultiTaskEnsemble,
    MultiTaskLoss,
    PyTorchEnsembleTrainer,
    save_pytorch_model,
    load_pytorch_model,
)

# 导入 PyTorch
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import accuracy_score, roc_auc_score
    TORCH_AVAILABLE = True
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"PyTorch 未安装: {e}")
    sys.exit(1)



# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='训练多时间框架多任务 Ensemble 模型',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument('--pairs', nargs='+', default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'])
    parser.add_argument('--timeframes', nargs='+', default=['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d'])
    parser.add_argument('--datadir', type=str, default='user_data/data/binance')
    parser.add_argument('--timerange', type=str, default='20250101-20250117')
    parser.add_argument('--hidden-dims', nargs='+', type=int, default=[256, 128, 64])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--use-attention', action='store_true', default=True)
    parser.add_argument('--no-attention', action='store_false', dest='use_attention')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--alpha', type=float, default=0.6)
    parser.add_argument('--beta', type=float, default=0.4)
    parser.add_argument('--output-dir', type=str, default='haze_models/multitask_ensemble')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--num-workers', type=int, default=4)

    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        logger.error("PyTorch 未安装！请运行: pip install torch")
        sys.exit(1)

    logger.info("=" * 80)
    logger.info("步骤 1: 加载多时间框架数据")
    logger.info("=" * 80)

    try:
        loader = MultiTimeframeDataLoader()
        dataset = loader.build_multi_tf_dataset(
            pairs=args.pairs,
            timeframes=args.timeframes,
            datadir=Path(args.datadir),
            start_date=args.timerange.split('-')[0],
            end_date=args.timerange.split('-')[1],
        )
        logger.info(f"数据集形状: {dataset['X'].shape}")
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        sys.exit(1)

    logger.info("=" * 80)
    logger.info("步骤 2: 生成多任务标签")
    logger.info("=" * 80)

    # 从数据集中提取 close 价格（假设 close 是第4个特征，索引为3）
    # 或者从第一个时间框架的第4个特征提取
    # 数据集形状: (n_samples, n_timeframes, n_features)
    # 我们使用第一个时间框架（1m）的 close 价格来生成标签
    close_prices = dataset['X'][:, 0, 3]  # 第一个时间框架，第4列（close）

    # 创建用于标签生成的 DataFrame
    df_for_labels = pd.DataFrame({
        'close': close_prices,
    }, index=pd.DatetimeIndex(dataset['timestamps']))

    labels = generate_multi_tf_labels(df_for_labels, horizon='3h', direction_threshold=0.001)

    logger.info("=" * 80)
    logger.info("步骤 3: 划分训练/验证/测试集")
    logger.info("=" * 80)

    valid_mask = ~(np.isnan(labels['direction']) | np.isnan(labels['return']))
    X = dataset['X'][valid_mask]
    y_direction = labels['direction'][valid_mask]
    y_return = labels['return'][valid_mask]

    logger.info(f"有效样本: {len(X)} / {len(dataset['X'])}")

    n_samples = len(X)
    train_idx = int(0.7 * n_samples)
    val_idx = int(0.85 * n_samples)

    X_train, X_val, X_test = X[:train_idx], X[train_idx:val_idx], X[val_idx:]
    y_dir_train, y_dir_val, y_dir_test = y_direction[:train_idx], y_direction[train_idx:val_idx], y_direction[val_idx:]
    y_ret_train, y_ret_val, y_ret_test = y_return[:train_idx], y_return[train_idx:val_idx], y_return[val_idx:]

    logger.info(f"训练集: {X_train.shape}, 正类比例: {y_dir_train.mean():.2%}")
    logger.info(f"验证集: {X_val.shape}, 正类比例: {y_dir_val.mean():.2%}")
    logger.info(f"测试集: {X_test.shape}, 正类比例: {y_dir_test.mean():.2%}")

    logger.info("=" * 80)
    logger.info("步骤 4: 创建 PyTorch DataLoader")
    logger.info("=" * 80)

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_dir_train),
        torch.FloatTensor(y_ret_train),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if args.device in ['cuda', 'auto'] else False,
    )

    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_dir_val),
        torch.FloatTensor(y_ret_val),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    logger.info(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}")

    logger.info("=" * 80)
    logger.info("步骤 5: 初始化多任务模型")
    logger.info("=" * 80)

    model = MultiTaskEnsemble(
        n_timeframes=len(args.timeframes),
        n_features=dataset['X'].shape[2],
        hidden_dims=args.hidden_dims,
        dropout=args.dropout,
        use_attention=args.use_attention,
    )

    loss_fn = MultiTaskLoss(alpha=args.alpha, beta=args.beta)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {n_params:,}")
    logger.info(f"使用 Attention: {args.use_attention}")
    logger.info(f"损失权重: alpha={args.alpha}, beta={args.beta}")

    logger.info("=" * 80)
    logger.info("步骤 6: 开始训练")
    logger.info("=" * 80)

    try:
        trainer = PyTorchEnsembleTrainer(
            model=model,
            loss_fn=loss_fn,
            learning_rate=args.learning_rate,
            device=args.device,
        )

        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            early_stopping_patience=10,
        )

    except Exception as e:
        logger.error(f"训练失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    logger.info("=" * 80)
    logger.info("步骤 7: 测试集评估")
    logger.info("=" * 80)

    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(y_dir_test),
        torch.FloatTensor(y_ret_test),
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    test_metrics = trainer.validate(test_loader)

    logger.info(f"测试集损失: {test_metrics['loss']:.4f}")
    logger.info(f"测试集分类损失: {test_metrics['cls_loss']:.4f}")
    logger.info(f"测试集回归损失: {test_metrics['reg_loss']:.4f}")

    logger.info("=" * 80)
    logger.info("步骤 8: 保存模型")
    logger.info("=" * 80)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        'config': {
            'n_timeframes': len(args.timeframes),
            'n_features': dataset['X'].shape[2],
            'hidden_dims': args.hidden_dims,
            'dropout': args.dropout,
            'use_attention': args.use_attention,
        },
        'training': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'alpha': args.alpha,
            'beta': args.beta,
        },
        'metrics': {
            'test_loss': test_metrics['loss'],
            'test_cls_loss': test_metrics['cls_loss'],
            'test_reg_loss': test_metrics['reg_loss'],
            'best_val_loss': min(history['val_loss']) if history['val_loss'] else float('inf'),
            'final_epoch': len(history['val_loss']),
        },
        'data': {
            'feature_names': dataset['feature_names'],
            'timeframes': args.timeframes,
            'pairs': args.pairs,
            'timerange': args.timerange,
        },
        'timestamp': datetime.now().isoformat(),
    }

    save_pytorch_model(model, metadata, output_dir / 'model.pt')

    history_path = output_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"✓ 训练历史已保存: {history_path}")

    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"✓ 训练配置已保存: {config_path}")

    print("\n" + "=" * 80)
    print("🎉 训练完成！")
    print("=" * 80)
    print(f"最佳验证损失: {min(history['val_loss']):.4f} (epoch {history['val_loss'].index(min(history['val_loss']))+1})")
    print(f"测试集总损失: {test_metrics['loss']:.4f}")
    print(f"测试集分类损失: {test_metrics['cls_loss']:.4f}")
    print(f"测试集回归损失: {test_metrics['reg_loss']:.4f}")
    print(f"模型保存路径: {output_dir}")
    print("=" * 80)
    print("\n下一步：")
    print(f"  1. 查看训练历史: cat {history_path}")
    print(f"  2. 集成到策略: 更新 config.haze.json 中的模型路径")
    print(f"  3. 运行回测验证模型效果")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\n训练被用户中断")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n训练失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
