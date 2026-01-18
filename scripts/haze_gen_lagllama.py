#!/usr/bin/env python3
"""
Lag-Llama 时序窗口 JSONL 数据生成器 - Turbo优化版

生成符合Lag-Llama模型要求的时序窗口格式训练数据

数据格式：
- 输入: [context_length=10, features=122] 时序窗口
- 输出: 方向分类(-1/0/1) + 回报回归(float)

特征维度: 122维
- 2个元数据: timestamp, coin_id
- 120个指标: 12时间框架 × 10特征 (9pySFG指标 + 1 imbalance)

性能优化（Turbo策略）：
✅ Numba JIT加速（parallel + fastmath）
✅ orjson序列化（2-3倍加速）
✅ 激进GC（及时释放内存）
✅ 10核心CPU优化
✅ 详细日志与进度显示

预期性能：
- CPU利用率: 90%+（10核心满载）
- 处理速度: 200-500样本/秒（Turbo加速）
- 总耗时: 5-10分钟（vs 标准模式10-15分钟）

Author: HazeTrade Team
Date: 2026-01-18
Version: 2.0.0 (Lag-Llama时序窗口格式 + Turbo优化)
Updated: 2026-01-18 (Turbo optimization integrated)
"""

import argparse
import logging
import sys
import psutil
import os
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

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
    LagLlamaFormatter,
    COIN_ENCODING,
    TIMEFRAMES,
    BASE_TIMEFRAME,
    INDICATOR_NAMES,
    DEFAULT_DIRECTION_THRESHOLD,
    DEFAULT_CONTEXT_LENGTH,
)

# Turbo优化：导入性能优化模块
from haze.utils.performance_optimizer import (
    PerformanceOptimizer,
    optimize_for_datagen
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s'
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

def process_single_pair(args) -> Tuple[str, List[dict]]:
    """
    处理单个交易对（用于多进程并行）- Lag-Llama时序窗口版本

    Args:
        args: (pair, datadir, direction_threshold, max_samples, context_length)

    Returns:
        Tuple[str, List[dict]]: (交易对名称, Lag-Llama记录列表)
    """
    pair, datadir, direction_threshold, max_samples, context_length = args

    # 获取币种编码
    if pair not in COIN_ENCODING:
        logger.error(f"❌ 未知的交易对: {pair}")
        return (pair, [])

    coin_id = COIN_ENCODING[pair]

    logger.info(f"🔄 开始处理 {pair}（{len(TIMEFRAMES)}个时间框架，时序窗口={context_length}）...")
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
            return (pair, [])

        # ✅ 内存优化：在对齐前先截断数据（如果指定max_samples）
        if max_samples and max_samples > 0:
            logger.info(f"⚠️  {pair}: 应用max_samples限制，截断到 {max_samples} 条样本")
            for tf, df in df_dict.items():
                if len(df) > max_samples + context_length:
                    df_dict[tf] = df.iloc[:max_samples + context_length].copy()
                    logger.info(f"   {tf}: {len(df)} → {len(df_dict[tf])} 条")
        
        # 验证数据质量
        loader.validate_data(df_dict, min_rows=context_length + 100)

        log_memory_usage(f"[{pair}] 加载后 - ")

        # ========== 步骤2: 时间对齐 ==========
        logger.info(f"🔄 {pair}: 对齐所有时间框架到 {BASE_TIMEFRAME}...")
        engineer = FeatureEngineer(base_timeframe=BASE_TIMEFRAME)
        aligned_dict = engineer.align_timeframes_to_base(df_dict)

        # 获取基准时间框架数据（用于最终特征拼接）
        base_df = aligned_dict[BASE_TIMEFRAME].copy()

        log_memory_usage(f"[{pair}] 对齐后 - ")

        # ========== 步骤3: 计算所有时间框架的指标 ==========
        logger.info(f"🔄 {pair}: 开始计算 {len(TIMEFRAMES)} 个时间框架的指标...")
        calculator = IndicatorCalculator()

        # 存储所有特征列
        all_feature_cols = []

        # ✅ P1优化：使用tqdm进度条显示时间框架处理进度
        # 逐个时间框架计算指标
        for tf_idx, tf in enumerate(tqdm(TIMEFRAMES, desc=f"{pair} 时间框架", leave=False), 1):
            
            # ✅ P0修复：检查时间框架是否存在于aligned_dict中
            if tf not in aligned_dict:
                logger.warning(f"⚠️ {pair}: 时间框架 {tf} 缺失，使用默认值（全0）填充")
                
                # 填充9个指标的默认特征（全0）
                for indicator_name in INDICATOR_NAMES:
                    feature_name = f"{tf}_{indicator_name}"
                    base_df[feature_name] = 0.0
                    all_feature_cols.append(feature_name)
                
                # 填充imbalance特征
                imbalance_feature = f"{tf}_imbalance"
                base_df[imbalance_feature] = 0.0
                all_feature_cols.append(imbalance_feature)
                
                continue  # 跳过正常计算流程，处理下一个时间框架

            # 正常计算流程（tf存在于aligned_dict中）
            tf_df = aligned_dict[tf]

            # 异步并发计算9个指标
            indicator_results = calculator.compute_indicators_sync(tf_df, INDICATOR_NAMES)

            # 提取并添加指标特征
            for indicator_name, ind_result in indicator_results:
                feature_name = f"{tf}_{indicator_name}"
                value = calculator.extract_indicator_value(indicator_name, ind_result)

                if value is not None:
                    base_df[feature_name] = value
                else:
                    # 使用默认值0.0
                    base_df[feature_name] = 0.0

                all_feature_cols.append(feature_name)

            # 计算imbalance特征
            imbalance = calculator.compute_imbalance_feature(tf_df)
            imbalance_feature = f"{tf}_imbalance"
            base_df[imbalance_feature] = imbalance
            all_feature_cols.append(imbalance_feature)

        logger.info(f"✅ {pair}: 指标计算完成，共 {len(all_feature_cols)} 个特征")
        
        # ✅ P0修复：验证特征数量，确保维度一致性
        NUM_FEATURES_PER_TIMEFRAME = len(INDICATOR_NAMES) + 1  # 9指标 + 1 imbalance = 10
        expected_feature_count = len(TIMEFRAMES) * NUM_FEATURES_PER_TIMEFRAME
        
        assert len(all_feature_cols) == expected_feature_count, \
            f"❌ {pair}: 特征数量错误！期望 {expected_feature_count}，实际 {len(all_feature_cols)}"
        
        logger.info(f"✅ {pair}: 特征数量验证通过 ({expected_feature_count}个，12时间框架 × 10特征)")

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

        log_memory_usage(f"[{pair}] 特征工程完成 - ")

        # ========== 步骤7: 转换为Lag-Llama时序窗口格式 ==========
        logger.info(f"🔄 {pair}: 转换为Lag-Llama时序窗口格式...")
        formatter = LagLlamaFormatter(context_length=context_length)

        lag_llama_records = formatter.dataframe_to_lag_llama_records(
            df=final_df,
            feature_cols=all_feature_cols,
            metadata_cols=['timestamp', 'coin_id']
        )

        # 验证第一条记录
        if lag_llama_records:
            is_valid = formatter.validate_lag_llama_record(lag_llama_records[0])
            if is_valid:
                logger.info(f"✅ {pair}: Lag-Llama格式验证通过")
            else:
                logger.error(f"❌ {pair}: Lag-Llama格式验证失败")

        log_memory_usage(f"[{pair}] 格式转换后 - ")

        # ========== 步骤8: 返回记录（改为主进程统一写入，避免多进程文件冲突）==========
        num_records = len(lag_llama_records)
        logger.info(f"✅ {pair}: 处理完成，生成 {num_records} 条时序窗口样本")

        # Turbo优化：激进GC清理内存（保留lag_llama_records，需要返回）
        del df_dict, aligned_dict, base_df, final_df
        PerformanceOptimizer.aggressive_gc()

        # ✅ P1优化：返回记录列表而非样本数，主进程统一写入文件
        return (pair, lag_llama_records)

    except Exception as e:
        logger.error(f"❌ {pair}: 处理失败 - {e}")
        import traceback
        logger.error(f"   详细错误: {traceback.format_exc()}")
        return (pair, [])


# ========== 主函数 ==========

def main():
    """主函数：解析参数并启动多进程处理（Turbo优化）"""
    # Turbo优化：启动时优化CPU设置（10核心）
    optimize_for_datagen(cpu_cores=10)

    parser = argparse.ArgumentParser(
        description='生成Lag-Llama时序窗口格式JSONL训练数据（Turbo优化版）'
    )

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
        default='./data/jsonl/crypto_lagllama_122d.jsonl',
        help='输出JSONL文件路径'
    )
    parser.add_argument(
        '--direction-threshold',
        type=float,
        default=DEFAULT_DIRECTION_THRESHOLD,
        help=f'方向分类阈值（默认：{DEFAULT_DIRECTION_THRESHOLD}）'
    )
    parser.add_argument(
        '--context-length',
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
        help=f'历史窗口长度（默认：{DEFAULT_CONTEXT_LENGTH}）'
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
    logger.info("🚀 Lag-Llama 时序窗口 JSONL 数据生成器 - Turbo优化版")
    logger.info(f"   CPU核心数: {cpu_count()}")
    logger.info(f"   使用进程数: {args.num_workers}")
    logger.info(f"   交易对数量: {len(args.pairs)}")
    logger.info(f"   交易对列表: {', '.join(args.pairs)}")
    logger.info(f"   时间框架数量: {len(TIMEFRAMES)}")
    logger.info(f"   时间框架列表: {', '.join(TIMEFRAMES)}")
    logger.info(f"   基准时间框架: {BASE_TIMEFRAME}")
    logger.info(f"   历史窗口长度: {args.context_length} (约{args.context_length * 5}分钟)")
    logger.info(f"   方向阈值: {args.direction_threshold}")
    logger.info(f"   orjson可用: {'✓ 是' if PerformanceOptimizer.check_orjson_available() else '✗ 否'}")
    logger.info(f"   输出文件: {args.output}")
    logger.info("=" * 80)
    logger.info(f"⏰ 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 清空输出文件（如果存在）
    output_path = Path(args.output)
    if output_path.exists():
        output_path.unlink()
        logger.info(f"🗑️  已删除旧文件: {output_path}")

    # 估算文件大小
    formatter = LagLlamaFormatter(context_length=args.context_length)
    estimated_samples_per_pair = 600000 - args.context_length  # 约60万条5m K线
    total_estimated_samples = estimated_samples_per_pair * len(args.pairs)
    estimated_size_mb = formatter.estimate_file_size(total_estimated_samples)

    logger.info(f"📊 预估数据规模:")
    logger.info(f"   每币种样本数: ~{estimated_samples_per_pair:,}")
    logger.info(f"   总样本数: ~{total_estimated_samples:,}")
    logger.info(f"   预估文件大小: ~{estimated_size_mb:.1f} MB")

    # ✅ P1优化：准备多进程参数（移除output参数，改为主进程统一写入）
    pair_args = [
        (
            pair,
            args.datadir,
            args.direction_threshold,
            args.max_samples,
            args.context_length
        )
        for pair in args.pairs
    ]

    # 多进程并行处理
    if args.num_workers > 1:
        logger.info(f"🚀 启动 {args.num_workers} 个并行工作进程...")
        with Pool(processes=args.num_workers) as pool:
            results = pool.map(process_single_pair, pair_args)
    else:
        logger.info("🚀 使用单进程模式...")
        results = [process_single_pair(arg) for arg in pair_args]

    # ✅ P1优化：主进程统一写入JSONL文件，避免多进程文件冲突
    logger.info("=" * 80)
    logger.info("📝 开始统一写入JSONL文件...")
    
    all_records = []
    for pair, records in results:
        if records:
            logger.info(f"   {pair}: {len(records):,} 条样本")
            all_records.extend(records)
        else:
            logger.warning(f"   {pair}: 0 条样本（处理失败）")
    
    total_samples = len(all_records)
    
    if total_samples > 0:
        writer = JSONLWriter(output_path=Path(args.output))
        num_written = writer.write_lag_llama_jsonl(
            records=all_records,
            append=False  # 主进程一次性写入，不使用追加模式
        )
        logger.info(f"✅ 写入完成: {num_written:,} 条样本")
    else:
        logger.error("❌ 没有生成任何样本，跳过文件写入")

    logger.info("=" * 80)
    logger.info(f"✅ 所有币种处理完成")
    logger.info(f"   总样本数: {total_samples:,}")
    logger.info(f"   输出文件: {args.output}")
    logger.info(f"⏰ 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)

    # 验证JSONL文件
    if total_samples > 0:
        writer = JSONLWriter(output_path=Path(args.output))
        if writer.validate_jsonl(sample_size=5):
            stats = writer.get_file_stats()
            logger.info(f"📊 文件统计:")
            logger.info(f"   行数: {stats['line_count']:,}")
            logger.info(f"   文件大小: {stats['file_size_mb']:.1f} MB")

            # 读取并显示第一条样本
            import json
            with open(args.output, 'r') as f:
                first_record = json.loads(f.readline())
                logger.info(f"📝 第一条样本示例:")
                logger.info(f"   序列形状: {len(first_record['input_features'])} × {len(first_record['input_features'][0])}")
                logger.info(f"   目标方向: {first_record['target_direction']}")
                logger.info(f"   目标回报: {first_record['target_return']:.6f}")


if __name__ == "__main__":
    main()
