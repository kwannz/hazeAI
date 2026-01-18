#!/usr/bin/env python3
"""
📘 Haze Ensemble 训练脚本 - CLI 入口
====================================================================

功能：
1. 从历史数据构建训练数据集
2. 训练 Ensemble（MLP + XGBoost + RandomForest + Meta-Learner）
3. 可选：运行 NSGA-II 优化寻找最佳超参数
4. 保存训练好的模型

使用方法：
    # 基础训练（使用默认超参数）
    python scripts/train_ensemble.py --config config.ensemble_training.json

    # NSGA-II 优化（24小时）
    python scripts/train_ensemble.py \\
        --config config.ensemble_training.json \\
        --optimize \\
        --n-gen 100 \\
        --pop-size 50

    # 指定数据范围（三年数据）
    python scripts/train_ensemble.py \\
        --config config.ensemble_training.json \\
        --timerange 20230101-20251231

作者：Claude Code
版本：v2.0-ml-ensemble
日期：2026-01-17
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from haze.models.ensemble import EnsembleTrainer
from haze.models.nsga2_optimizer import NSGA2Optimizer
from haze.indicators.feature_selector import select_core_features, get_core_feature_names

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==================== 数据加载 ====================

def load_historical_data(
    pairs: List[str],
    timeframe: str,
    datadir: Path,
    timerange: str,
) -> pd.DataFrame:
    """
    从 Freqtrade 数据目录加载历史数据

    Args:
        pairs: 交易对列表（如 ['BTC/USDT:USDT', 'ETH/USDT:USDT']）
        timeframe: 时间周期（如 '5m'）
        datadir: 数据目录路径
        timerange: 时间范围（如 '20230101-20251231'）

    Returns:
        合并的 DataFrame
    """

    logger.info(f"加载历史数据: {pairs}, {timeframe}, {timerange}")

    all_data = []

    for pair in pairs:
        # Freqtrade 数据文件命名：BTC_USDT_USDT-5m.feather 或 BTC_USDT_USDT-5m-futures.feather
        pair_filename = pair.replace('/', '_').replace(':', '_')
        feather_path = datadir / f"{pair_filename}-{timeframe}.feather"
        feather_futures_path = datadir / f"{pair_filename}-{timeframe}-futures.feather"
        json_path = datadir / f"{pair_filename}-{timeframe}.json"

        if feather_futures_path.exists():
            logger.info(f"加载 {pair} 数据（Feather Futures 格式）...")
            df = pd.read_feather(feather_futures_path)
        elif feather_path.exists():
            logger.info(f"加载 {pair} 数据（Feather 格式）...")
            df = pd.read_feather(feather_path)
        elif json_path.exists():
            logger.info(f"加载 {pair} 数据（JSON 格式）...")
            df = pd.read_json(json_path)
        else:
            logger.warning(f"未找到 {pair} 数据文件，跳过")
            continue

        # 添加交易对标识
        df['pair'] = pair
        all_data.append(df)

    if not all_data:
        raise FileNotFoundError(f"未找到任何数据文件在 {datadir}")

    # 合并数据
    combined_df = pd.concat(all_data, ignore_index=True)

    # 过滤时间范围
    if timerange:
        start_date, end_date = timerange.split('-')
        # 转换为 UTC 时区感知的 datetime，避免时区比较错误
        start_date = pd.Timestamp(datetime.strptime(start_date, '%Y%m%d'), tz='UTC')
        end_date = pd.Timestamp(datetime.strptime(end_date, '%Y%m%d'), tz='UTC')

        combined_df['date'] = pd.to_datetime(combined_df['date'])
        combined_df = combined_df[
            (combined_df['date'] >= start_date) &
            (combined_df['date'] <= end_date)
        ]

    logger.info(f"✓ 数据加载完成: {len(combined_df)} 行，时间范围: {combined_df['date'].min()} - {combined_df['date'].max()}")

    return combined_df


# ==================== 标签生成 ====================

def create_labels(
    df: pd.DataFrame,
    label_type: str,
    direction_threshold: float,
    future_window: int,
) -> pd.Series:
    """
    创建训练标签

    Args:
        df: 包含 OHLCV 的 DataFrame
        label_type: 标签类型 ('future_direction_3h')
        direction_threshold: 方向阈值（0.1% = 0.001）
        future_window: 未来窗口（36根5分钟K线 = 3小时）

    Returns:
        标签 Series（二分类：0/1）
    """

    logger.info(f"创建标签: {label_type}, 阈值={direction_threshold}, 窗口={future_window}")

    if label_type == "future_direction_3h":
        # 计算未来 N 根K线的收益率
        future_return = df['close'].shift(-future_window) / df['close'] - 1.0

        # 二分类标签
        # 1 = 看涨（收益率 > threshold）
        # 0 = 看跌/中性（收益率 <= threshold）
        labels = (future_return > direction_threshold).astype(int)

        # 丢弃中性样本（-threshold 到 +threshold）
        neutral_mask = (future_return.abs() <= direction_threshold)
        labels[neutral_mask] = -1  # 标记为无效

        # 移除无效标签
        valid_mask = (labels != -1) & labels.notna()
        logger.info(f"✓ 标签生成完成: {valid_mask.sum()} 个有效样本（丢弃 {(~valid_mask).sum()} 个中性/无效样本）")

        return labels, valid_mask

    else:
        raise ValueError(f"不支持的标签类型: {label_type}")


# ==================== 数据集构建 ====================

def build_dataset(
    df: pd.DataFrame,
    feature_names: List[str],
    label_name: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, np.ndarray]:
    """
    构建训练/验证/测试数据集

    Args:
        df: 包含特征和标签的 DataFrame
        feature_names: 特征名称列表
        label_name: 标签列名
        train_ratio: 训练集比例
        val_ratio: 验证集比例

    Returns:
        数据集字典 {'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'}
    """

    logger.info(f"构建数据集: 特征={len(feature_names)}, 标签={label_name}")

    # 提取特征和标签
    missing_features = [f for f in feature_names if f not in df.columns]
    if missing_features:
        raise ValueError(f"缺失特征: {missing_features[:10]}...")

    X = df[feature_names].values
    y = df[label_name].values

    # 移除 NaN
    valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X = X[valid_mask]
    y = y[valid_mask]

    logger.info(f"有效样本: {len(X)} / {len(df)}")

    # 时间序列划分（保持时间顺序）
    n_samples = len(X)
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)

    X_train = X[:train_size]
    y_train = y[:train_size]

    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]

    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]

    logger.info(f"✓ 数据集划分完成:")
    logger.info(f"   训练集: {len(X_train)} 样本")
    logger.info(f"   验证集: {len(X_val)} 样本")
    logger.info(f"   测试集: {len(X_test)} 样本")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
    }


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description="Haze Ensemble 训练脚本")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="训练配置文件路径（JSON）"
    )

    parser.add_argument(
        "--optimize",
        action="store_true",
        help="启用 NSGA-II 优化"
    )

    parser.add_argument(
        "--n-gen",
        type=int,
        default=100,
        help="NSGA-II 代数（默认100）"
    )

    parser.add_argument(
        "--pop-size",
        type=int,
        default=50,
        help="NSGA-II 种群大小（默认50）"
    )

    parser.add_argument(
        "--timerange",
        type=str,
        default=None,
        help="时间范围（格式：20230101-20251231）"
    )

    args = parser.parse_args()

    # ==================== 1. 加载配置 ====================

    logger.info(f"加载配置文件: {args.config}")
    with open(args.config, 'r') as f:
        config = json.load(f)

    pairs = config.get("pairs", ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"])
    timeframe = config.get("timeframe", "5m")
    datadir = Path(config.get("datadir", "user_data/data/binance"))
    output_dir = Path(config.get("output_dir", "haze_models/ensemble_training"))
    label_name = config.get("label", "future_direction_3h")
    direction_threshold = config.get("direction_threshold", 0.001)

    # 使用命令行参数覆盖配置
    if args.timerange:
        timerange = args.timerange
    else:
        timerange = config.get("timerange", "20230101-20251231")  # 三年数据

    # ==================== 2. 加载数据 ====================

    logger.info("=" * 80)
    logger.info("步骤 1: 加载历史数据")
    logger.info("=" * 80)

    df = load_historical_data(pairs, timeframe, datadir, timerange)

    # ==================== 3. 计算指标特征（假设已经计算好）====================

    logger.info("=" * 80)
    logger.info("步骤 2: 验证特征完整性")
    logger.info("=" * 80)

    # 获取核心特征列表
    core_features = get_core_feature_names()

    # 验证特征是否存在
    missing_features = [f for f in core_features if f not in df.columns]
    if missing_features:
        logger.error(f"缺失特征: {missing_features}")
        logger.error("请先运行策略计算所有pySFG指标！")
        sys.exit(1)

    logger.info(f"✓ 所有核心特征已准备: {len(core_features)} 个")

    # ==================== 4. 创建标签 ====================

    logger.info("=" * 80)
    logger.info("步骤 3: 创建训练标签")
    logger.info("=" * 80)

    future_window = 36  # 3小时 = 36根5分钟K线
    labels, valid_mask = create_labels(df, label_name, direction_threshold, future_window)

    df[label_name] = labels
    df = df[valid_mask].copy()

    # ==================== 5. 构建数据集 ====================

    logger.info("=" * 80)
    logger.info("步骤 4: 构建训练/验证/测试数据集")
    logger.info("=" * 80)

    dataset = build_dataset(
        df,
        feature_names=core_features,
        label_name=label_name,
        train_ratio=0.70,
        val_ratio=0.15,
    )

    # ==================== 6. 训练 Ensemble ====================

    logger.info("=" * 80)
    if args.optimize:
        logger.info(f"步骤 5: NSGA-II 优化（{args.n_gen} 代 × {args.pop_size} 个体）")
    else:
        logger.info("步骤 5: 训练 Ensemble（默认超参数）")
    logger.info("=" * 80)

    if args.optimize:
        # NSGA-II 优化
        nsga2_config = config.get("nsga2", {})

        # 定义超参数搜索空间
        param_space = {
            'mlp': {
                'hidden_sizes': config.get("hyperparams", {}).get("mlp", {}).get("hidden_sizes_options", [[32, 16], [64, 32], [128, 64]]),
                'dropout': tuple(config.get("hyperparams", {}).get("mlp", {}).get("dropout_range", [0.0, 0.3])),
                'learning_rate': tuple(config.get("hyperparams", {}).get("mlp", {}).get("learning_rate_range", [1e-4, 5e-3])),
                'epochs': config.get("hyperparams", {}).get("mlp", {}).get("epochs_options", [20, 50, 100]),
            },
            'xgboost': {
                'max_depth': tuple(config.get("hyperparams", {}).get("xgboost", {}).get("max_depth_range", [3, 10])),
                'learning_rate': tuple(config.get("hyperparams", {}).get("xgboost", {}).get("learning_rate_range", [0.01, 0.3])),
                'n_estimators': config.get("hyperparams", {}).get("xgboost", {}).get("n_estimators_options", [100, 300, 500]),
                'subsample': tuple(config.get("hyperparams", {}).get("xgboost", {}).get("subsample_range", [0.6, 1.0])),
            },
            'random_forest': {
                'n_estimators': config.get("hyperparams", {}).get("random_forest", {}).get("n_estimators_options", [100, 300, 500]),
                'max_depth': config.get("hyperparams", {}).get("random_forest", {}).get("max_depth_options", [10, 20, 30, None]),
                'min_samples_split': tuple(config.get("hyperparams", {}).get("random_forest", {}).get("min_samples_split_range", [2, 10])),
            },
            'meta_learner': {
                'hidden_sizes': config.get("hyperparams", {}).get("meta_learner", {}).get("hidden_sizes_options", [[16], [32], [16, 8]]),
                'dropout': tuple(config.get("hyperparams", {}).get("meta_learner", {}).get("dropout_range", [0.0, 0.1])),
                'learning_rate': tuple(config.get("hyperparams", {}).get("meta_learner", {}).get("learning_rate_range", [1e-3, 5e-3])),
            },
        }

        # 定义回测函数（占位符，实际需要调用 Freqtrade）
        def backtest_fn(ensemble_dir):
            # 这里应该调用 Freqtrade 回测
            # 返回: {'sharpe_ratio', 'max_drawdown_pct', 'win_rate', 'profit_factor', 'calmar_ratio'}
            logger.warning("回测函数占位符，返回模拟数据")
            return {
                'sharpe_ratio': np.random.uniform(0.5, 2.0),
                'max_drawdown_pct': np.random.uniform(5.0, 20.0),
                'win_rate': np.random.uniform(0.4, 0.7),
                'profit_factor': np.random.uniform(1.0, 3.0),
                'calmar_ratio': np.random.uniform(1.0, 4.0),
            }

        # 运行 NSGA-II 优化
        optimizer = NSGA2Optimizer({}, param_space)
        best_config, pareto_configs = optimizer.optimize(
            dataset=dataset,
            backtest_fn=backtest_fn,
            n_gen=args.n_gen,
            pop_size=args.pop_size,
            output_dir=output_dir / "nsga2_results",
        )

        # 使用最佳配置重新训练
        logger.info("使用最佳超参数重新训练 Ensemble...")
        trainer = EnsembleTrainer(best_config)
        metrics = trainer.train(dataset, output_dir / "ensemble_nsga2_optimized")

    else:
        # 默认超参数训练
        default_config = {
            "mlp": {
                "hidden_sizes": [64, 32],
                "dropout": 0.1,
                "learning_rate": 1e-3,
                "epochs": 50,
                "batch_size": 256,
            },
            "xgboost": {
                "max_depth": 5,
                "learning_rate": 0.1,
                "n_estimators": 300,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            "random_forest": {
                "n_estimators": 300,
                "max_depth": 20,
                "min_samples_split": 5,
            },
            "meta_learner": {
                "hidden_sizes": [16],
                "dropout": 0.0,
                "learning_rate": 5e-3,
                "epochs": 30,
            },
        }

        trainer = EnsembleTrainer(default_config)
        metrics = trainer.train(dataset, output_dir / "baseline_ensemble")

    # ==================== 7. 输出结果 ====================

    logger.info("=" * 80)
    logger.info("训练完成！")
    logger.info("=" * 80)
    logger.info(f"模型保存路径: {output_dir}")
    logger.info(f"训练指标: {metrics}")

    # 创建配置文件模板（用于策略集成）
    strategy_config = {
        "m4promax": {
            "enabled": True,
            "model_path": str(output_dir / ("ensemble_nsga2_optimized" if args.optimize else "baseline_ensemble")),
            "features": core_features,
            "use_prediction_entry": True,
            "use_prediction_exit": False,
            "prediction_task": "classification",
            "ensemble_long_threshold": 0.55,
            "ensemble_short_threshold": 0.45,
            "accelerator": "auto",
            "backend": "mlx",
        }
    }

    config_output_path = output_dir / "strategy_config.json"
    with open(config_output_path, 'w') as f:
        json.dump(strategy_config, f, indent=2)

    logger.info(f"✓ 策略配置已保存: {config_output_path}")
    logger.info("\n下一步：")
    logger.info("  1. 更新 config.haze.json 中的 m4promax.model_path")
    logger.info("  2. 运行回测: haze backtesting --strategy HazeStrategy --config config.haze.json")


if __name__ == "__main__":
    main()
