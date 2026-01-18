#!/usr/bin/env python3
"""
JSONL 数据生成器 - 多时间框架版本（120维特征）- Turbo优化版

充分利用 M4 Pro Max 16核心 + 128GB 性能
【架构升级 + Turbo优化】
1. 多时间框架融合：12个时间框架（1m~1w）
2. 特征维度：12时间框架 × 10指标 = 120维输入特征
3. 多进程并行：3个币种同时处理
4. 异步并发：每个币种内指标异步计算
5. Numba JIT加速：标签计算和特征标准化（parallel + fastmath）
6. Turbo优化：10核心CPU + orjson + 激进GC

时间框架列表（12个）：
1m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w

特征工程：
- 时间对齐：所有时间框架对齐到5m粒度（forward fill）
- 指标计算：每个时间框架独立计算10个pySFG指标
- 输入格式：[timestamp, coin_id, tf1_ind1, tf1_ind2, ..., tf12_ind10]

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
Updated: 2026-01-18 (Turbo optimization integrated)
"""

import argparse
import logging
import sys
import psutil
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from multiprocessing import Pool, cpu_count
from functools import partial
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from numba import jit, prange
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.indicators.registry import IndicatorRegistry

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

# 币种编码映射
COIN_ENCODING = {
    'BTC/USDT:USDT': 0,
    'ETH/USDT:USDT': 1,
    'SOL/USDT:USDT': 2
}

# 12个时间框架列表（从细到粗）
TIMEFRAMES = [
    '1m',   # 1分钟
    '5m',   # 5分钟（主时间框架，用于对齐）
    '15m',  # 15分钟
    '30m',  # 30分钟
    '1h',   # 1小时
    '2h',   # 2小时
    '4h',   # 4小时
    '6h',   # 6小时
    '12h',  # 12小时
    '1d',   # 1天
    '3d',   # 3天
    '1w'    # 1周
]

# 指标名称列表（9个pySFG指标 + imbalance单独计算 = 10个特征/时间框架）
INDICATOR_NAMES = [
    'ai_supertrend',
    'market_structure_fvg',
    'ai_momentum_index',
    'pd_array_breaker',
    'dynamic_macd_ha',
    'volume_algo_profile',
    'linear_regression_zones',
    'pivot_signals',
    'atr2_signals'
]

# 主时间框架（用于标签计算和时间对齐基准）
BASE_TIMEFRAME = '5m'


# ========== Numba 加速函数 ==========

@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def compute_labels_numba(close_prices, threshold):
    """
    使用 numba 加速标签计算（Turbo优化：parallel + fastmath）

    Args:
        close_prices: numpy array of close prices
        threshold: direction classification threshold

    Returns:
        target_return, target_direction
    """
    n = len(close_prices)
    target_return = np.zeros(n - 1)
    target_direction = np.zeros(n - 1, dtype=np.int32)

    for i in prange(n - 1):
        ret = (close_prices[i + 1] - close_prices[i]) / close_prices[i]
        target_return[i] = ret

        if ret > threshold:
            target_direction[i] = 1
        elif ret < -threshold:
            target_direction[i] = -1
        else:
            target_direction[i] = 0

    return target_return, target_direction


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def minmax_scale_numba(data):
    """
    使用 numba 加速 MinMax 标准化（Turbo优化：parallel + fastmath）

    Args:
        data: 2D numpy array [n_samples, n_features]

    Returns:
        scaled_data: 标准化后的数据
    """
    n_samples, n_features = data.shape
    scaled = np.zeros_like(data)

    for j in prange(n_features):
        col = data[:, j]
        min_val = np.min(col)
        max_val = np.max(col)

        if max_val > min_val:
            for i in range(n_samples):
                scaled[i, j] = (col[i] - min_val) / (max_val - min_val)
        else:
            # 如果列所有值相同，设为 0.5
            for i in range(n_samples):
                scaled[i, j] = 0.5

    return scaled


# ========== 监控工具函数 ==========

def log_memory_usage(prefix=""):
    """记录当前内存使用情况"""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    mem_mb = mem_info.rss / 1024 / 1024
    mem_percent = process.memory_percent()
    logger.info(f"{prefix}内存使用: {mem_mb:.1f} MB ({mem_percent:.1f}%)")


# ========== 时间对齐函数 ==========

def align_timeframes_to_base(df_dict, base_timeframe='5m'):
    """
    将所有时间框架的数据对齐到基准时间框架（5m）

    Args:
        df_dict: {timeframe: DataFrame} 字典
        base_timeframe: 基准时间框架（默认5m）

    Returns:
        aligned_dict: 对齐后的 {timeframe: DataFrame} 字典
    """
    if base_timeframe not in df_dict:
        raise ValueError(f"基准时间框架 {base_timeframe} 不存在于数据中")

    # 获取基准时间框架的索引（最细粒度）
    base_index = df_dict[base_timeframe].index

    aligned_dict = {}

    for tf, df in df_dict.items():
        if tf == base_timeframe:
            # 基准时间框架不需要对齐
            aligned_dict[tf] = df
        else:
            # 其他时间框架：reindex到基准索引，使用forward fill
            aligned_df = df.reindex(base_index, method='ffill')

            # 填充缺失值（时间框架开始前的数据）
            aligned_df = aligned_df.fillna(method='bfill')

            aligned_dict[tf] = aligned_df

            logger.debug(f"   对齐 {tf}: {len(df)} → {len(aligned_df)} 行")

    return aligned_dict


# ========== 异步并发计算函数 ==========

async def compute_indicators_async(df, indicator_names, loop):
    """
    异步并发计算所有指标

    Args:
        df: DataFrame
        indicator_names: 指标名称列表
        loop: asyncio event loop

    Returns:
        List of (indicator_name, result) tuples
    """
    # 使用 ThreadPoolExecutor 来异步执行指标计算
    with ThreadPoolExecutor(max_workers=min(len(indicator_names), cpu_count())) as executor:
        tasks = []
        for name in indicator_names:
            task = loop.run_in_executor(executor, compute_single_indicator, (name, df))
            tasks.append(task)

        # 并发执行所有任务
        results = await asyncio.gather(*tasks)
        return results


def extract_indicator_value(indicator_name, ind_result, default_value=0.0):
    """
    从指标计算结果中提取单个数值列（精确列名版本）

    基于5个agents 100%源码验证，修正2个列名错误：
    - dynamic_macd_ha: macd_hist → macd_ha_close
    - pivot_signals: pivot_topshift → pivot_buy_signal

    Args:
        indicator_name: 指标名称
        ind_result: 指标计算结果 DataFrame
        default_value: 默认值

    Returns:
        Series: 提取的数值列
    """
    if ind_result is None or ind_result.empty:
        return None

    # ✅ 精确列名映射表（基于5个agents源码验证）
    # Agent aca2cf7 (Opus): dynamic_macd_ha修正
    # Agent a97fe65 (Opus): pivot_signals修正
    COLUMN_MAP = {
        'ai_supertrend': 'ai_st_direction',         # float (-1/1) ✓
        'market_structure_fvg': 'ms_active_fvg_count',  # int (0-N) ✓
        'ai_momentum_index': 'ai_mom_knn',          # float (-200~200) ✓
        'pd_array_breaker': 'pd_equilibrium',       # float ✓
        'dynamic_macd_ha': 'macd_ha_close',         # ⚠️ 修正: macd_hist → macd_ha_close
        'volume_algo_profile': 'vol_prof_poc',      # float ✓
        'linear_regression_zones': 'linreg_slope',  # float (-5~5) ✓
        'pivot_signals': 'pivot_buy_signal',        # ⚠️ 修正: pivot_topshift → pivot_buy_signal (bool)
        'atr2_signals': 'atr2_mlmi',                # float (-100~100) ✓
    }

    # 需要编码的分类特征（暂不使用，保留扩展）
    CATEGORICAL_ENCODING = {
        'ms_trend': {'bullish': 1, 'bearish': -1, 'unknown': 0},
        'linreg_trend': {'bullish': 1, 'bearish': -1, 'neutral': 0},
    }

    # 获取推荐列名
    target_col = COLUMN_MAP.get(indicator_name)

    if target_col and target_col in ind_result.columns:
        value = ind_result[target_col]

        # ✅ 新增：处理布尔值转换为int（pivot_buy_signal）
        if value.dtype == 'bool':
            logger.info(f"  → 转换 {target_col} (bool) 为 int")
            value = value.astype(int)

        # 处理分类特征编码（如果需要）
        if target_col in CATEGORICAL_ENCODING:
            value = value.map(CATEGORICAL_ENCODING[target_col]).fillna(0)

        logger.info(f"✓ 指标 {indicator_name}: 提取列 '{target_col}' (dtype: {value.dtype})")
        return value

    # 回退：记录警告并返回None（使用默认值0.0）
    logger.warning(f"⚠️ 指标 {indicator_name} 的推荐列 {target_col} 不存在于结果中")
    logger.debug(f"   可用列: {list(ind_result.columns)}")
    return None


def compute_single_indicator(args):
    """
    计算单个指标（用于并行）

    Args:
        args: (indicator_name, df)

    Returns:
        (indicator_name, result_df)
    """
    indicator_name, df = args

    try:
        logger.info(f"   🔹 开始计算指标: {indicator_name}")
        registry = IndicatorRegistry()
        indicator = registry.get_indicator(indicator_name)
        result = indicator.compute(df)
        logger.info(f"   ✅ 完成指标: {indicator_name} ({len(result)} 行)")
        return (indicator_name, result)
    except Exception as e:
        logger.error(f"   ❌ 计算 {indicator_name} 失败: {e}")
        import traceback
        logger.error(f"   详细错误: {traceback.format_exc()}")
        return (indicator_name, None)


def process_single_pair(args):
    """
    处理单个交易对（用于并行）- 多时间框架版本

    Args:
        args: (pair, datadir, direction_threshold, max_samples)

    Returns:
        List[Dict]: JSONL记录列表（120维特征）
    """
    pair, datadir, direction_threshold, max_samples = args

    logger.info(f"🔄 开始处理 {pair}（12个时间框架）...")
    log_memory_usage(f"[{pair}] 开始前 - ")

    try:
        # 1. 加载12个时间框架的数据
        logger.info(f"🔄 {pair}: 加载 {len(TIMEFRAMES)} 个时间框架...")
        loader = MultiTimeframeDataLoader()
        df_dict = loader.load_multiple_timeframes(
            pair=pair,
            timeframes=TIMEFRAMES,
            datadir=Path(datadir)
        )

        if not df_dict or len(df_dict) == 0:
            logger.error(f"❌ {pair}: 无法加载任何时间框架数据")
            return []

        # 检查每个时间框架数据
        for tf in TIMEFRAMES:
            if tf not in df_dict or df_dict[tf] is None or len(df_dict[tf]) == 0:
                logger.warning(f"⚠️  {pair}: 时间框架 {tf} 数据缺失或为空")
            else:
                logger.info(f"   ✅ {tf}: {len(df_dict[tf])} 条K线")

        # 添加 timestamp 列到所有 DataFrame
        for tf, df in df_dict.items():
            if df is not None and 'timestamp' not in df.columns:
                df['timestamp'] = pd.to_datetime(df.index)

        # 2. 时间对齐到基准时间框架（5m）
        logger.info(f"🔄 {pair}: 对齐所有时间框架到 {BASE_TIMEFRAME}...")
        aligned_dict = align_timeframes_to_base(df_dict, BASE_TIMEFRAME)

        base_df = aligned_dict[BASE_TIMEFRAME]
        logger.info(f"✅ {pair}: 对齐完成，基准时间框架有 {len(base_df)} 条K线")
        log_memory_usage(f"[{pair}] 加载+对齐后 - ")

        # 3. 为每个时间框架计算120个指标（12 TF × 10 indicators）
        logger.info(f"🔄 {pair}: 开始计算 {len(TIMEFRAMES)} 个时间框架的指标...")
        
        # 初始化结果DataFrame（基于5m基准时间框架）
        result = base_df.copy()
        all_feature_cols = []  # 记录所有特征列名（用于后续标准化）
        
        # 双重循环：外层时间框架，内层指标
        for tf_idx, tf in enumerate(TIMEFRAMES, 1):
            logger.info(f"🔄 {pair}: [{tf_idx}/{len(TIMEFRAMES)}] 处理 {tf} 时间框架...")
            
            # 获取当前时间框架对齐后的数据
            tf_df = aligned_dict[tf]
            
            # 异步并发计算10个指标
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                indicator_results = loop.run_until_complete(
                    compute_indicators_async(tf_df, INDICATOR_NAMES, loop)
                )
                logger.info(f"   ✅ {tf}: 异步计算完成，获得 {len(indicator_results)} 个指标结果")
            except Exception as e:
                logger.error(f"   ❌ {tf}: 异步计算失败: {e}")
                import traceback
                logger.error(f"   详细错误:\n{traceback.format_exc()}")
                # 继续处理下一个时间框架
                indicator_results = [(ind, None) for ind in INDICATOR_NAMES]
            finally:
                loop.close()
            
            # 提取并命名特征（格式：{timeframe}_{indicator}）
            for indicator_name, ind_result in indicator_results:
                feature_name = f"{tf}_{indicator_name}"
                value = extract_indicator_value(indicator_name, ind_result)
                
                if value is not None:
                    result[feature_name] = value
                    all_feature_cols.append(feature_name)
                else:
                    # 使用默认值
                    result[feature_name] = 0.0
                    all_feature_cols.append(feature_name)
            
            # 计算当前时间框架的 imbalance 特征
            volume_ratio = tf_df['volume'].pct_change().fillna(0)
            imbalance_feature = f"{tf}_imbalance"
            result[imbalance_feature] = volume_ratio.clip(-1, 1)
            all_feature_cols.append(imbalance_feature)
            
            logger.info(f"   ✅ {tf}: 完成 11 个特征 (10指标 + imbalance)")
        
        logger.info(f"✅ {pair}: 所有时间框架指标计算完成，共 {len(all_feature_cols)} 个特征")
        log_memory_usage(f"[{pair}] 指标计算后 - ")
        
        # Turbo优化：激进GC清理中间变量
        del aligned_dict, df_dict
        PerformanceOptimizer.aggressive_gc()

        # 4. 计算标签（基于5m基准时间框架，使用 numba 加速）
        logger.info(f"🔄 {pair}: 使用 Numba 计算标签（基于 {BASE_TIMEFRAME} 时间框架）...")
        close_prices = result['close'].values
        target_return, target_direction = compute_labels_numba(close_prices, direction_threshold)

        result = result[:-1].copy()  # 移除最后一行
        result['target_return'] = target_return
        result['target_direction'] = target_direction

        # 统计标签分布
        label_dist = {
            '上涨': int((target_direction == 1).sum()),
            '中性': int((target_direction == 0).sum()),
            '下跌': int((target_direction == -1).sum())
        }
        logger.info(f"✅ {pair}: 标签计算完成 - {label_dist}")

        # 5. 特征标准化（使用 numba 加速 120 个特征）
        logger.info(f"🔄 {pair}: 使用 Numba 标准化 {len(all_feature_cols)} 个特征...")
        
        # 提取特征矩阵并使用 numba 标准化
        feature_matrix = result[all_feature_cols].values
        scaled_features = minmax_scale_numba(feature_matrix)
        result[all_feature_cols] = scaled_features
        logger.info(f"✅ {pair}: 特征标准化完成 ({len(all_feature_cols)} 个特征)")

        # 6. 生成JSONL记录（122维特征向量）
        logger.info(f"🔄 {pair}: 开始生成 JSONL 记录（122维特征）...")
        coin_id = COIN_ENCODING[pair]
        samples = []
        total_rows = len(result)
        progress_interval = max(10000, total_rows // 10)  # 每10%报告一次

        for i, (idx, row) in enumerate(result.iterrows()):
            timestamp = int(idx.timestamp())

            # 构建122维输入特征向量
            input_features = [
                float(timestamp),  # 1
                float(coin_id)     # 2
            ]
            
            # 添加120个指标特征（按顺序：12个时间框架 × 10个特征）
            for feature_name in all_feature_cols:
                input_features.append(float(row[feature_name]))


            record = {
                "input_features": input_features,
                "target_direction": int(row['target_direction']),
                "target_return": float(row['target_return'])
            }

            samples.append(record)

            # 进度报告
            if (i + 1) % progress_interval == 0:
                progress = (i + 1) / total_rows * 100
                logger.info(f"   📊 {pair}: JSONL生成进度 {progress:.1f}% ({i+1}/{total_rows})")

            # 限制样本数
            if max_samples and len(samples) >= max_samples:
                logger.info(f"   ⚠️ {pair}: 达到最大样本数限制 {max_samples}")
                break

        logger.info(f"✅ {pair}: 生成 {len(samples)} 条JSONL样本")
        log_memory_usage(f"[{pair}] 处理完成 - ")
        return samples

    except Exception as e:
        logger.error(f"❌ 处理 {pair} 失败: {e}")
        import traceback
        traceback.print_exc()
        return []


def main():
    """主函数 - 多进程并行版本（Turbo优化）"""
    # Turbo优化：启动时优化CPU设置（10核心）
    optimize_for_datagen(cpu_cores=10)

    parser = argparse.ArgumentParser(
        description='生成 JSONL 数据（多进程并行 + Turbo优化）'
    )
    parser.add_argument(
        '--pairs',
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表'
    )
    # timeframe参数已移除 - 现在使用全局TIMEFRAMES常量（12个时间框架）
    parser.add_argument(
        '--datadir',
        default='./user_data/data/binance',
        help='数据目录'
    )
    parser.add_argument(
        '--output',
        default='./data/jsonl/crypto_training.jsonl',
        help='输出文件'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='每个币种最大样本数'
    )
    parser.add_argument(
        '--direction-threshold',
        type=float,
        default=0.005,
        help='方向分类阈值'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=None,
        help='并行工作进程数（默认=CPU核心数）'
    )

    args = parser.parse_args()

    # 确定工作进程数
    num_workers = args.num_workers or cpu_count()

    logger.info("=" * 80)
    logger.info(f"🚀 多进程并行 JSONL 数据生成 - Turbo优化版")
    logger.info(f"   CPU核心数: {cpu_count()}")
    logger.info(f"   使用进程数: {num_workers}")
    logger.info(f"   交易对数量: {len(args.pairs)}")
    logger.info(f"   交易对列表: {', '.join(args.pairs)}")
    logger.info(f"   时间框架数量: {len(TIMEFRAMES)}")
    logger.info(f"   时间框架列表: {', '.join(TIMEFRAMES)}")
    logger.info(f"   基准时间框架: {BASE_TIMEFRAME}")
    logger.info(f"   方向阈值: {args.direction_threshold}")
    logger.info(f"   特征维度: {len(TIMEFRAMES) * 11 + 2} (122维)")
    logger.info(f"   orjson可用: {'✓ 是' if PerformanceOptimizer.check_orjson_available() else '✗ 否'}")
    logger.info("=" * 80)

    # 准备参数（已移除timeframe参数）
    pair_args = [
        (pair, args.datadir, args.direction_threshold, args.max_samples)
        for pair in args.pairs
    ]

    # 并行处理所有交易对
    start_time = datetime.now()
    logger.info(f"⏰ 开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    with Pool(min(len(args.pairs), num_workers)) as pool:
        results = pool.map(process_single_pair, pair_args)

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    logger.info(f"⏰ 结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"⏱️  总耗时: {duration:.1f} 秒 ({duration/60:.1f} 分钟)")

    # 合并结果
    logger.info("🔄 合并所有币种的样本...")
    all_samples = []
    for i, samples in enumerate(results):
        logger.info(f"   币种 {i+1}/{len(results)}: 获得 {len(samples)} 条样本")
        all_samples.extend(samples)
    logger.info(f"✅ 合并完成，共 {len(all_samples)} 条样本")

    # 打乱顺序
    logger.info("🔄 随机打乱样本顺序...")
    np.random.shuffle(all_samples)
    logger.info("✅ 打乱完成")

    # 写入文件（Turbo优化：使用orjson）
    logger.info(f"🔄 写入文件: {args.output}")
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    use_orjson = PerformanceOptimizer.check_orjson_available()
    logger.info(f"   使用序列化: {'orjson (2-3倍加速)' if use_orjson else 'json (标准)'}")

    write_progress_interval = max(10000, len(all_samples) // 10)
    with open(output_file, 'w') as f:
        for i, record in enumerate(all_samples):
            line = PerformanceOptimizer.serialize_json(record, use_orjson=use_orjson)
            f.write(line + '\n')
            if (i + 1) % write_progress_interval == 0:
                progress = (i + 1) / len(all_samples) * 100
                logger.info(f"   📝 写入进度: {progress:.1f}% ({i+1}/{len(all_samples)})")

    logger.info(f"✅ 文件写入完成: {output_file}")

    # 统计信息
    logger.info("📊 统计最终结果...")
    direction_dist = {-1: 0, 0: 0, 1: 0}
    return_stats = []
    for sample in all_samples:
        direction_dist[sample['target_direction']] += 1
        return_stats.append(sample['target_return'])

    # 计算回报统计
    return_stats = np.array(return_stats)
    mean_return = np.mean(return_stats)
    std_return = np.std(return_stats)
    min_return = np.min(return_stats)
    max_return = np.max(return_stats)

    # 计算方向分布百分比
    total = len(all_samples)
    up_pct = direction_dist[1] / total * 100 if total > 0 else 0
    neutral_pct = direction_dist[0] / total * 100 if total > 0 else 0
    down_pct = direction_dist[-1] / total * 100 if total > 0 else 0

    logger.info("=" * 80)
    logger.info(f"✅ 多时间框架数据生成完成！")
    logger.info(f"   📁 输出文件: {output_file}")
    logger.info(f"   📈 总样本数: {len(all_samples):,}")
    logger.info(f"   🎯 特征维度: 122维 (timestamp + coin_id + 120指标)")
    logger.info(f"   📊 时间框架: {len(TIMEFRAMES)}个 ({', '.join(TIMEFRAMES)})")
    logger.info(f"   ⏱️  总耗时: {duration:.1f} 秒 ({duration/60:.1f} 分钟)")
    logger.info(f"   🚀 处理速度: {len(all_samples)/duration:.1f} 样本/秒")
    logger.info("")
    logger.info(f"   📊 方向分布:")
    logger.info(f"      🟢 上涨: {direction_dist[1]:,} ({up_pct:.1f}%)")
    logger.info(f"      ⚪ 中性: {direction_dist[0]:,} ({neutral_pct:.1f}%)")
    logger.info(f"      🔴 下跌: {direction_dist[-1]:,} ({down_pct:.1f}%)")
    logger.info("")
    logger.info(f"   📊 回报统计:")
    logger.info(f"      均值: {mean_return*100:.4f}%")
    logger.info(f"      标准差: {std_return*100:.4f}%")
    logger.info(f"      最小值: {min_return*100:.4f}%")
    logger.info(f"      最大值: {max_return*100:.4f}%")
    logger.info("=" * 80)

    # 显示示例
    logger.info("\n样本示例（前3条）：")
    for i, sample in enumerate(all_samples[:3], 1):
        logger.info(f"  样本 {i}: {json.dumps(sample, indent=2)}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
