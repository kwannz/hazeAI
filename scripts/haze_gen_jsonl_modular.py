#!/usr/bin/env python3
"""
JSONL 数据生成器 - Bug修复版本

✅ Bug修复（2026-01-18）:
1. 移除三层嵌套进程池 → 单层并行架构（币种串行，时间框架并行）
2. 修复DataFrame索引对齐问题 → 使用.values
3. 添加特征维度验证 → 防止静默失败
4. Numba函数使用显式循环 → 避免编译问题

架构（优化后）：
1. 数据加载: JSONLDataLoader
2. 特征工程: FeatureEngineer（时间对齐、标签计算、标准化）
3. 指标计算: IndicatorCalculator（线程池并发）
4. JSONL写入: JSONLWriter

Author: HazeTrade Team
Date: 2026-01-18
Version: 2.1.0 (Bug修复 + 架构优化)
"""

import argparse
import logging
import sys
import psutil
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional
from multiprocessing import cpu_count  # ✅ 移除Pool导入
from concurrent.futures import ProcessPoolExecutor
import asyncio

import pandas as pd

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入模块化组件
from haze.data.jsonl_generator import (
    JSONLDataLoader,
    IndicatorCalculator,
    FeatureEngineer,
    JSONLWriter,
    COIN_ENCODING,
    TIMEFRAMES,
    BASE_TIMEFRAME,
    INDICATOR_NAMES,
    DEFAULT_DIRECTION_THRESHOLD,
    serialize_dataframe,  # ✅ 新增：通用序列化工具
    deserialize_dataframe,
)

# ✅ 优化：改进多进程日志格式（添加进程ID便于调试）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [PID:%(process)d] %(processName)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ========== 监控工具函数 ==========

def log_memory_usage(prefix=""):
    """记录当前内存使用情况"""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    mem_mb = mem_info.rss / 1024 / 1024
    mem_percent = process.memory_percent()
    logger.info(f"{prefix}内存使用: {mem_mb:.1f} MB ({mem_percent:.1f}%)")


# ========== 核心处理函数 ==========

def process_single_timeframe(
    args: Tuple[str, Dict[str, Dict[str, Any]], str]
) -> Tuple[str, pd.DataFrame]:
    """
    处理单个时间框架的指标计算（用于并行）

    Args:
        args: (tf, aligned_dict, calculator, pair_name) 元组

    Returns:
        (timeframe, features_df): 时间框架和计算好的特征DataFrame
    """
    tf, aligned_dict_serialized, pair_name = args

    try:
        logger.info(f"   🔄 [{pair_name}] 处理时间框架: {tf}")

        # ✅ 使用通用工具函数反序列化（保留时区信息）
        aligned_dict = {
            tf_key: deserialize_dataframe(df_dict)
            for tf_key, df_dict in aligned_dict_serialized.items()
        }

        tf_df = aligned_dict[tf]

        # ✅ 修复Bug #1: 改用线程池避免第三层进程池嵌套
        calculator = IndicatorCalculator(use_process_pool=False)

        # 计算指标
        indicator_results = calculator.compute_indicators_sync(tf_df, INDICATOR_NAMES)

        # 提取特征（基准DataFrame）
        base_df = aligned_dict[BASE_TIMEFRAME].copy()
        all_feature_cols = []

        for indicator_name, ind_result in indicator_results:
            feature_name = f"{tf}_{indicator_name}"
            value = calculator.extract_indicator_value(indicator_name, ind_result)

            if value is not None:
                base_df[feature_name] = value
            else:
                base_df[feature_name] = 0.0

            all_feature_cols.append(feature_name)

        # 计算imbalance特征
        imbalance = calculator.compute_imbalance_feature(tf_df)
        imbalance_feature = f"{tf}_imbalance"
        base_df[imbalance_feature] = imbalance
        all_feature_cols.append(imbalance_feature)

        logger.info(f"   ✅ [{pair_name}] {tf} 完成，{len(all_feature_cols)} 个特征")

        # 返回时间框架名称和特征DataFrame
        return (tf, base_df[all_feature_cols])

    except Exception as e:
        logger.error(f"   ❌ [{pair_name}] 处理时间框架 {tf} 失败: {e}")
        import traceback
        logger.error(f"   详细错误: {traceback.format_exc()}")
        return (tf, pd.DataFrame())  # 返回空DataFrame


def process_single_pair(
    args: Tuple[str, str, float, Optional[int], str]
) -> int:
    """
    处理单个交易对（用于多进程并行）

    Args:
        args: (pair, datadir, direction_threshold, max_samples, output_path)
            - pair: str - 交易对名称（如'BTC/USDT:USDT'）
            - datadir: str - 数据目录路径
            - direction_threshold: float - 方向分类阈值
            - max_samples: Optional[int] - 最大样本数（可选）
            - output_path: str - 输出JSONL文件路径

    Returns:
        int: 生成的样本数量
    """
    pair, datadir, direction_threshold, max_samples, output_path = args

    # 获取币种编码
    if pair not in COIN_ENCODING:
        logger.error(f"❌ 未知的交易对: {pair}")
        return 0

    coin_id = COIN_ENCODING[pair]

    logger.info(f"🔄 开始处理 {pair}（{len(TIMEFRAMES)}个时间框架）...")
    log_memory_usage(f"[{pair}] 开始前 - ")

    try:
        # ========== 步骤1: 加载数据 ==========
        logger.info(f"🔄 {pair}: 加载 {len(TIMEFRAMES)} 个时间框架...")
        loader = JSONLDataLoader()
        df_dict = loader.load_pair_data(
            pair=pair,
            timeframes=TIMEFRAMES,
            datadir=Path(datadir)
        )

        if not df_dict:
            logger.error(f"❌ {pair}: 无法加载数据")
            return 0

        # 验证数据质量
        loader.validate_data(df_dict, min_rows=100)

        log_memory_usage(f"[{pair}] 加载后 - ")

        # ========== 步骤2: 时间对齐 ==========
        logger.info(f"🔄 {pair}: 对齐所有时间框架到 {BASE_TIMEFRAME}...")
        engineer = FeatureEngineer(base_timeframe=BASE_TIMEFRAME)
        aligned_dict = engineer.align_timeframes_to_base(df_dict)

        # 获取基准时间框架数据（用于最终特征拼接）
        base_df = aligned_dict[BASE_TIMEFRAME].copy()

        log_memory_usage(f"[{pair}] 对齐后 - ")

        # ========== 步骤3: 并行计算所有时间框架的指标 ==========
        logger.info(f"🔄 {pair}: 使用进程池并行计算 {len(TIMEFRAMES)} 个时间框架...")

        # ✅ 使用通用工具函数序列化（保留时区信息）
        aligned_dict_serialized = {
            tf_key: serialize_dataframe(df)
            for tf_key, df in aligned_dict.items()
        }

        # 准备并行任务参数
        tf_tasks = [(tf, aligned_dict_serialized, pair) for tf in TIMEFRAMES]

        # 使用进程池并行处理12个时间框架
        with ProcessPoolExecutor(max_workers=min(12, cpu_count())) as executor:
            tf_results = list(executor.map(process_single_timeframe, tf_tasks))

        # 合并所有时间框架的特征
        all_feature_cols = []
        for tf, features_df in tf_results:
            if features_df.empty:
                logger.warning(f"⚠️  {pair}: {tf} 时间框架特征为空，跳过")
                continue

            # ✅ 修复Bug #2: 使用.values避免序列化后的索引对齐问题
            for col in features_df.columns:
                base_df[col] = features_df[col].values
                all_feature_cols.append(col)

        logger.info(f"✅ {pair}: 并行指标计算完成，共 {len(all_feature_cols)} 个特征")

        # ✅ 添加特征维度验证：防止时间框架失败导致特征数不足
        expected_features = len(TIMEFRAMES) * (len(INDICATOR_NAMES) + 1)  # 12 TF × 10 features
        if len(all_feature_cols) != expected_features:
            failed_tfs = [tf for tf, features_df in tf_results if features_df.empty]
            raise ValueError(
                f"❌ {pair}: 特征维度不匹配！期望 {expected_features} 个特征，"
                f"实际 {len(all_feature_cols)} 个。失败的时间框架: {failed_tfs}。"
                f"特征数不足会导致训练数据损坏，终止处理。"
            )

        log_memory_usage(f"[{pair}] 指标计算后 - ")

        # ========== 步骤4: 计算标签 ==========
        logger.info(f"🔄 {pair}: 计算标签...")
        base_df_with_labels = engineer.compute_labels(
            base_df,
            direction_threshold=direction_threshold
        )

        # ========== 步骤5: 添加元数据特征 ==========
        logger.info(f"🔄 {pair}: 添加元数据特征...")
        base_df_with_labels = engineer.add_metadata_features(
            base_df_with_labels,
            coin_id=coin_id
        )

        # ========== 步骤6: 特征标准化 ==========
        logger.info(f"🔄 {pair}: 标准化 {len(all_feature_cols)} 个特征...")
        final_df = engineer.normalize_features(
            base_df_with_labels,
            feature_cols=all_feature_cols,
            use_numba=True
        )

        # 限制样本数量（如果指定）
        if max_samples and max_samples > 0 and len(final_df) > max_samples:
            final_df = final_df.iloc[:max_samples].copy()
            logger.info(f"⚠️  {pair}: 限制样本数量为 {max_samples}")

        log_memory_usage(f"[{pair}] 特征工程完成 - ")

        # ========== 步骤7: 写入JSONL ==========
        logger.info(f"🔄 {pair}: 写入JSONL文件...")
        writer = JSONLWriter(output_path=Path(output_path))

        num_records = writer.write_jsonl(
            df=final_df,
            feature_cols=all_feature_cols,
            metadata_cols=['timestamp', 'coin_id'],
            append=True  # 多币种追加写入
        )

        logger.info(f"✅ {pair}: 处理完成，生成 {num_records} 条样本")

        # 清理内存
        del df_dict, aligned_dict, base_df, final_df
        import gc
        gc.collect()

        return num_records

    except Exception as e:
        logger.error(f"❌ {pair}: 处理失败 - {e}")
        import traceback
        logger.error(f"   详细错误: {traceback.format_exc()}")
        return 0


# ========== 主函数 ==========

def main():
    """主函数：解析参数并启动多进程处理"""
    parser = argparse.ArgumentParser(description='生成JSONL训练数据（模块化版本）')

    parser.add_argument(
        '--pairs',
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表（默认：BTC ETH SOL）'
    )
    parser.add_argument(
        '--datadir',
        type=str,
        default='./user_data/data/binance',
        help='Freqtrade数据目录'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./data/jsonl/crypto_training_122d.jsonl',
        help='输出JSONL文件路径'
    )
    parser.add_argument(
        '--direction-threshold',
        type=float,
        default=DEFAULT_DIRECTION_THRESHOLD,
        help=f'方向分类阈值（默认：{DEFAULT_DIRECTION_THRESHOLD}）'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='每个币种的最大样本数（用于测试）'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=cpu_count(),
        help=f'并行工作进程数（默认：{cpu_count()}）'
    )

    args = parser.parse_args()

    # 打印配置信息
    logger.info("=" * 80)
    logger.info("🚀 多进程并行 JSONL 数据生成 - 模块化版本")
    logger.info(f"   CPU核心数: {cpu_count()}")
    logger.info(f"   使用进程数: {args.num_workers}")
    logger.info(f"   交易对数量: {len(args.pairs)}")
    logger.info(f"   交易对列表: {', '.join(args.pairs)}")
    logger.info(f"   时间框架数量: {len(TIMEFRAMES)}")
    logger.info(f"   时间框架列表: {', '.join(TIMEFRAMES)}")
    logger.info(f"   基准时间框架: {BASE_TIMEFRAME}")
    logger.info(f"   方向阈值: {args.direction_threshold}")
    logger.info(f"   输出文件: {args.output}")
    logger.info("=" * 80)
    logger.info(f"⏰ 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 清空输出文件（如果存在）
    output_path = Path(args.output)
    if output_path.exists():
        output_path.unlink()
        logger.info(f"🗑️  已删除旧文件: {output_path}")

    # 准备多进程参数
    pair_args = [
        (pair, args.datadir, args.direction_threshold, args.max_samples, args.output)
        for pair in args.pairs
    ]

    # ✅ 修复Bug #1: 移除币种级别的进程池，避免三层嵌套
    # 改为串行处理币种，在时间框架级别并行（单层并行架构）
    logger.info("🚀 串行处理币种（避免嵌套进程池），时间框架并行处理...")
    results = [process_single_pair(arg) for arg in pair_args]

    # 统计结果
    total_samples = sum(results)

    logger.info("=" * 80)
    logger.info(f"✅ 所有币种处理完成")
    logger.info(f"   总样本数: {total_samples}")
    logger.info(f"   输出文件: {args.output}")
    logger.info(f"⏰ 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)

    # 验证JSONL文件
    if total_samples > 0:
        writer = JSONLWriter(output_path=Path(args.output))
        if writer.validate_jsonl(sample_size=10):
            stats = writer.get_file_stats()
            logger.info(f"📊 文件统计: {stats['line_count']} 行, {stats['file_size_mb']} MB")


if __name__ == "__main__":
    main()
