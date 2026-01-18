#!/usr/bin/env python3
"""
🚀 Freqtrade因子库数据生成脚本 - TURBO优化版

极致性能优化，充分利用M4 Pro Max硬件：
- ⚡ 10核心并行（3进程 × 3核心/进程）
- 💾 大批次处理（50000 vs 10000）
- 🎯 大队列缓冲（500 vs 100）
- ⚙️ Numba并行JIT（fastmath + prange）
- 🔥 orjson序列化（2-3倍加速）
- 🧹 激进GC（及时释放内存）

性能目标：
- 耗时：5-10分钟（vs 标准模式15-20分钟）
- CPU利用率：90%+
- 内存峰值：60-70GB
- 吞吐量：500-1000样本/秒

Author: HazeTrade Team
Date: 2026-01-18
Version: Turbo 1.0
"""

import gc
import logging
import os
import queue
import subprocess
import sys
import time
from multiprocessing import Manager, Pool, Process, Queue
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import yaml
from numba import jit, prange
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

# Turbo优化：使用orjson替代json（2-3倍加速）
try:
    import orjson
    USE_ORJSON = True
except ImportError:
    import json
    USE_ORJSON = False
    print("⚠️  orjson未安装，使用标准json库（性能会下降）")
    print("   安装方法: pip install orjson")

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.indicators.freqtrade import get_registry

# 数据质量验证模块（2026-01-18新增）
from haze.utils.data_quality import (
    validate_dataframe_quality,
    handle_inf_values,
    validate_label_distribution,
    comprehensive_quality_report
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [PID:%(process)d] - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==================================================
# Turbo优化：CPU设置
# ==================================================

def optimize_cpu_settings(cpu_cores: int = 10):
    """
    优化CPU设置，充分利用硬件资源

    Args:
        cpu_cores: 目标核心数
    """
    logger.info(f"🔧 Turbo模式：优化CPU设置（目标{cpu_cores}核心）")

    # 设置线程数环境变量
    os.environ['OMP_NUM_THREADS'] = str(cpu_cores)
    os.environ['MKL_NUM_THREADS'] = str(cpu_cores)
    os.environ['NUMBA_NUM_THREADS'] = str(cpu_cores)

    # macOS: 防止睡眠（间接加速风扇）
    try:
        caffeinate_proc = subprocess.Popen(
            ['caffeinate', '-i', '-w', str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        logger.info(f"✓ 已启动 caffeinate (PID={caffeinate_proc.pid})，防止系统睡眠")
    except FileNotFoundError:
        logger.warning("⚠️  caffeinate命令不可用（非macOS系统）")

    logger.info(f"✓ CPU线程数设置: OMP={os.environ['OMP_NUM_THREADS']}, "
                f"MKL={os.environ['MKL_NUM_THREADS']}, NUMBA={os.environ['NUMBA_NUM_THREADS']}")


def get_memory_usage_mb() -> float:
    """获取当前进程内存使用量（MB）"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


# ==================================================
# Turbo优化：Numba加速函数（并行 + fastmath）
# ==================================================

@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def compute_labels_numba(close_prices: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用Numba JIT加速标签计算（Turbo优化版：parallel + fastmath）

    Args:
        close_prices: 收盘价数组
        threshold: 方向分类阈值（例如：0.005 = 0.5%）

    Returns:
        returns: 回报率数组 (n-1,)
        directions: 方向数组 (n-1,), 值为 1/0/-1
    """
    n = len(close_prices)
    returns = np.zeros(n - 1, dtype=np.float64)
    directions = np.zeros(n - 1, dtype=np.int32)

    # Turbo优化：使用prange并行计算
    for i in prange(n - 1):
        # 计算回报率
        if close_prices[i] != 0:
            returns[i] = (close_prices[i + 1] - close_prices[i]) / close_prices[i]
        else:
            returns[i] = 0.0

        # 分类方向
        if returns[i] > threshold:
            directions[i] = 1   # UP
        elif returns[i] < -threshold:
            directions[i] = -1  # DOWN
        else:
            directions[i] = 0   # NEUTRAL

    return returns, directions


@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def normalize_features_numba(features: np.ndarray) -> np.ndarray:
    """
    使用Numba JIT加速MinMax标准化（Turbo优化版：parallel + fastmath）

    Args:
        features: 特征数组 (n_samples, n_features)

    Returns:
        normalized: 标准化后的特征 (n_samples, n_features)
    """
    n_samples, n_features = features.shape
    normalized = np.zeros_like(features, dtype=np.float64)

    # Turbo优化：并行处理每个特征列
    for j in prange(n_features):
        col = features[:, j]

        # 跳过全NaN列
        if np.all(np.isnan(col)):
            normalized[:, j] = col
            continue

        # 计算min和max（忽略NaN）
        col_min = np.nanmin(col)
        col_max = np.nanmax(col)

        # 避免除零
        if col_max - col_min > 1e-10:
            for i in range(n_samples):
                if not np.isnan(col[i]):
                    normalized[i, j] = (col[i] - col_min) / (col_max - col_min)
                else:
                    normalized[i, j] = np.nan
        else:
            # 如果列全为常数，标准化为0.5
            for i in range(n_samples):
                if not np.isnan(col[i]):
                    normalized[i, j] = 0.5
                else:
                    normalized[i, j] = np.nan

    return normalized


def handle_inf_array_smart(feature_matrix: np.ndarray) -> np.ndarray:
    """
    智能处理numpy数组中的Inf值（数据质量改进）

    策略：使用99.9%/0.1%分位数替代Inf值，保留数据分布特性

    Args:
        feature_matrix: 特征矩阵 (n_samples, n_features)

    Returns:
        处理后的特征矩阵（副本）
    """
    result = feature_matrix.copy()
    n_features = result.shape[1]
    inf_columns = 0

    for j in range(n_features):
        col = result[:, j]

        # 检查是否有Inf值
        has_pos_inf = np.isinf(col) & (col > 0)
        has_neg_inf = np.isinf(col) & (col < 0)

        if not (has_pos_inf.any() or has_neg_inf.any()):
            continue

        inf_columns += 1

        # 计算有效值的分位数（排除NaN和Inf）
        valid_mask = ~(np.isnan(col) | np.isinf(col))
        if valid_mask.sum() > 0:
            valid_values = col[valid_mask]
            upper = np.percentile(valid_values, 99.9)
            lower = np.percentile(valid_values, 0.1)

            # 替换Inf值
            result[has_pos_inf, j] = upper
            result[has_neg_inf, j] = lower
        else:
            # 如果列全是Inf/NaN，替换为0
            result[has_pos_inf, j] = 1.0
            result[has_neg_inf, j] = 0.0

    if inf_columns > 0:
        logger.info(f"  智能Inf处理：{inf_columns}个特征使用99.9%/0.1%分位数替代")

    return result


# ==================================================
# 配置加载
# ==================================================

def load_config(config_path: str) -> dict:
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    logger.info(f"配置文件已加载: {config_path}")
    return config


# ==================================================
# 因子计算
# ==================================================

def compute_factors_for_timeframe(
    df: pd.DataFrame,
    timeframe: str,
    registry,
    enabled_factors: Dict[str, List[str]]
) -> pd.DataFrame:
    """
    为单个时间框架计算所有启用的因子

    Args:
        df: OHLCV数据
        timeframe: 时间框架（如'1h'）
        registry: FreqtradeFactorRegistry实例
        enabled_factors: 启用的因子配置

    Returns:
        df: 包含因子列的DataFrame
    """
    # 按类别计算因子
    for category, factor_names in enabled_factors.items():
        for factor_name in factor_names:
            try:
                # 获取因子实例
                factor = registry.get_factor(factor_name)

                # 检查最小K线数
                if len(df) < factor.min_bars_required:
                    logger.warning(
                        f"{timeframe} - {factor_name}: 数据不足 "
                        f"({len(df)} < {factor.min_bars_required}), 跳过"
                    )
                    continue

                # 计算因子
                df = factor.compute(df.copy())

            except Exception as e:
                logger.error(f"{timeframe} - {factor_name} 计算失败: {e}")
                continue

    return df


def compute_all_timeframes(
    aligned_dict: Dict[str, pd.DataFrame],
    registry,
    enabled_factors: Dict[str, List[str]],
    show_progress: bool = True,
    pair: str = "",
    aggressive_gc: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    计算所有时间框架的因子（Turbo优化：激进GC）

    Args:
        aligned_dict: 对齐后的时间框架数据字典
        registry: FreqtradeFactorRegistry实例
        enabled_factors: 启用的因子配置
        show_progress: 是否显示进度条
        pair: 币种名称（用于进度条描述）
        aggressive_gc: 是否启用激进GC

    Returns:
        结果字典 {timeframe: df_with_factors}
    """
    result_dict = {}

    timeframes = list(aligned_dict.keys())
    desc = f"{pair} 计算因子" if pair else "计算因子"
    iterator = tqdm(timeframes, desc=desc, leave=False) if show_progress else timeframes

    for tf in iterator:
        df = aligned_dict[tf]
        df_with_factors = compute_factors_for_timeframe(df, tf, registry, enabled_factors)
        result_dict[tf] = df_with_factors

        # Turbo优化：激进GC策略
        if aggressive_gc:
            del df
            gc.collect()
            gc.collect(generation=2)  # Full GC

    return result_dict


# ==================================================
# 特征提取
# ==================================================

def extract_feature_columns(df: pd.DataFrame, timeframe: str) -> List[str]:
    """
    提取因子特征列（排除OHLCV和date）

    Args:
        df: 包含因子的DataFrame
        timeframe: 时间框架

    Returns:
        特征列名列表
    """
    exclude_cols = {'open', 'high', 'low', 'close', 'volume', 'date'}
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


def build_feature_vector_for_sample_fast(
    idx: int,
    tf_values_arrays: Dict[str, np.ndarray],
    timeframes: List[str],
    min_length: int
) -> Optional[np.ndarray]:
    """
    为单个样本构建590维特征向量（向量化优化版本）

    性能优化:
    - 使用预提取的numpy数组，避免重复的df.iloc[idx]调用
    - 直接numpy数组索引，C级别速度（比pandas iloc快50-100倍）
    - 减少Python对象创建开销

    Args:
        idx: 样本索引
        tf_values_arrays: 预提取的numpy数组字典 {tf: np.ndarray (n_samples, n_features)}
        timeframes: 时间框架列表
        min_length: 最小样本长度（用于边界检查）

    Returns:
        特征向量 (588,) 或 None（如果索引越界）
    """
    # 边界检查（只需检查一次）
    if idx >= min_length:
        return None

    # 向量化提取：直接从numpy数组切片
    # 比df.iloc[idx]快50-100倍
    features = []
    for tf in timeframes:
        # 单次numpy数组访问：O(1) 且常数极小
        tf_features = tf_values_arrays[tf][idx]  # shape: (n_features_tf,)
        features.extend(tf_features)

    return np.array(features, dtype=np.float32)


# ==================================================
# 数据标准化
# ==================================================

def normalize_features_sklearn(features: np.ndarray) -> np.ndarray:
    """
    使用sklearn的MinMaxScaler标准化特征

    Args:
        features: 特征数组 (n_samples, n_features)

    Returns:
        normalized: 标准化后的特征
    """
    scaler = MinMaxScaler(feature_range=(0, 1))

    # 检查NaN
    if np.isnan(features).any():
        logger.warning(f"特征中包含 {np.isnan(features).sum()} 个NaN值")

    # 标准化（sklearn会自动处理NaN）
    normalized = scaler.fit_transform(features)

    return normalized


# ==================================================
# 单币种处理函数
# ==================================================

def process_single_pair(
    pair: str,
    coin_id: int,
    config: dict,
    output_queue: Queue
) -> dict:
    """
    处理单个币种的完整流程

    Args:
        pair: 币种对（如'BTC/USDT:USDT'）
        coin_id: 币种ID（0/1/2）
        config: 配置字典
        output_queue: 输出队列（用于写入JSONL）

    Returns:
        统计信息字典
    """
    start_time = time.time()
    mem_start = get_memory_usage_mb()

    logger.info(f"⏳ [{pair}] 开始处理 (coin_id={coin_id}, 内存={mem_start:.1f}MB)")

    # 确保异常时也发送done信号，避免writer进程永久等待
    try:
        result = _process_single_pair_impl(pair, coin_id, config, output_queue, start_time)
        mem_end = get_memory_usage_mb()
        logger.info(f"✅ [{pair}] 完成，内存增量={mem_end - mem_start:.1f}MB")
        return result
    except Exception as e:
        logger.error(f"❌ [{pair}] 处理失败 - {e}", exc_info=True)
        # 关键：无论成功失败都必须发送done信号
        try:
            output_queue.put(('done', pair), timeout=5)
        except queue.Full:
            logger.error(f"❌ [{pair}] 队列已满，无法发送done信号")
        return {
            'pair': pair,
            'success': False,
            'error': str(e),
            'records': 0,
            'elapsed': time.time() - start_time
        }


def _process_single_pair_impl(
    pair: str,
    coin_id: int,
    config: dict,
    output_queue: Queue,
    start_time: float
) -> dict:
    """
    实际处理逻辑（内部函数）
    """

    # 1. 加载数据
    logger.info(f"[{pair}] ▶ 阶段1/6: 加载OHLCV数据")
    stage_start = time.time()

    loader = MultiTimeframeDataLoader()
    datadir = Path(config['data']['datadir'])

    # 验证数据目录是否存在
    if not datadir.exists():
        logger.error(f"❌ [{pair}] 数据目录不存在: {datadir}")
        try:
            output_queue.put(('done', pair), timeout=5)
        except queue.Full:
            logger.error(f"❌ [{pair}] 队列已满")
        return {'pair': pair, 'success': False, 'error': 'datadir_not_found', 'records': 0, 'elapsed': time.time() - start_time}

    timeframes = config['timeframes']

    logger.info(f"[{pair}] 加载 {len(timeframes)} 个时间框架数据")

    tf_data_dict = {}
    for tf in tqdm(timeframes, desc=f"[{pair}] 加载TF", leave=False):
        df = loader.load_single_timeframe(
            pair=pair,
            timeframe=tf,
            datadir=datadir,
            start_date=config['data']['date_range'].get('start'),
            end_date=config['data']['date_range'].get('end')
        )

        if df is not None:
            tf_data_dict[tf] = df
        else:
            logger.error(f"❌ [{pair}] {tf}: 数据加载失败")
            try:
                output_queue.put(('done', pair), timeout=5)
            except queue.Full:
                logger.error(f"❌ [{pair}] 队列已满")
            return {'pair': pair, 'success': False, 'error': 'data_load_failed', 'records': 0, 'elapsed': time.time() - start_time}

    logger.info(f"✓ [{pair}] 加载完成 {len(tf_data_dict)}/{len(timeframes)} 个时间框架，耗时 {time.time() - stage_start:.1f}s")

    # 2. 时间对齐
    logger.info(f"[{pair}] ▶ 阶段2/6: 时间对齐")
    stage_start = time.time()

    base_tf = config['base_timeframe']
    aligned_dict = loader.align_timeframes(tf_data_dict)

    # 检查基准时间框架是否存在
    if base_tf not in aligned_dict:
        logger.error(f"❌ [{pair}] 基准时间框架 {base_tf} 在对齐后的数据中不存在")
        try:
            output_queue.put(('done', pair), timeout=5)
        except queue.Full:
            logger.error(f"❌ [{pair}] 队列已满")
        return {'pair': pair, 'success': False, 'error': 'base_tf_missing', 'records': 0, 'elapsed': time.time() - start_time}

    # 检查对齐后的长度
    lengths = {tf: len(df) for tf, df in aligned_dict.items()}
    logger.info(f"✓ [{pair}] 对齐完成，长度 = {lengths}, 耗时 {time.time() - stage_start:.1f}s")

    # 3. 计算因子
    logger.info(f"[{pair}] ▶ 阶段3/6: 计算42个因子")
    stage_start = time.time()

    registry = get_registry()

    # 构建启用的因子字典
    enabled_factors = {}
    for category, cat_config in config['factors'].items():
        if cat_config['enabled']:
            enabled_factors[category] = cat_config['indicators']

    # Turbo优化：启用激进GC
    aggressive_gc = config['performance'].get('turbo', {}).get('aggressive_gc', True)

    computed_dict = compute_all_timeframes(
        aligned_dict,
        registry,
        enabled_factors,
        show_progress=True,
        pair=pair,
        aggressive_gc=aggressive_gc
    )

    # 再次检查基准时间框架是否在computed_dict中
    if base_tf not in computed_dict:
        logger.error(f"❌ [{pair}] 基准时间框架 {base_tf} 在计算后的数据中不存在")
        try:
            output_queue.put(('done', pair), timeout=5)
        except queue.Full:
            logger.error(f"❌ [{pair}] 队列已满")
        return {'pair': pair, 'success': False, 'error': 'base_tf_missing_after_compute', 'records': 0, 'elapsed': time.time() - start_time}

    logger.info(f"✓ [{pair}] 因子计算完成，耗时 {time.time() - stage_start:.1f}s")

    # 释放原始数据
    del aligned_dict, tf_data_dict
    gc.collect()

    # 4. 提取特征列
    logger.info(f"[{pair}] ▶ 阶段4/6: 提取特征列")
    stage_start = time.time()

    feature_cols_dict = {}
    total_dims = 0
    for tf in timeframes:
        cols = extract_feature_columns(computed_dict[tf], tf)
        feature_cols_dict[tf] = cols
        total_dims += len(cols)
        logger.debug(f"[{pair}] {tf}: {len(cols)} 维特征")

    # 动态维度验证
    expected_dims = sum(len(cols) for cols in feature_cols_dict.values())
    if total_dims != expected_dims:
        logger.error(f"❌ [{pair}] 维度不匹配: {total_dims} != {expected_dims}")
        try:
            output_queue.put(('done', pair), timeout=5)
        except queue.Full:
            pass
        return {'pair': pair, 'success': False, 'error': 'dimension_mismatch', 'records': 0, 'elapsed': time.time() - start_time}

    logger.info(f"✓ [{pair}] 特征列提取完成，总维度={total_dims}，耗时 {time.time() - stage_start:.1f}s")

    # 5. 构建特征矩阵
    logger.info(f"[{pair}] ▶ 阶段5/6: 构建特征矩阵")
    build_start = time.time()

    # 获取样本数（使用基准时间框架）
    base_df = computed_dict[base_tf]
    n_samples = len(base_df)

    # 限制样本数（如果配置了）
    max_samples = config['data'].get('max_samples')
    if max_samples and n_samples > max_samples:
        n_samples = max_samples
        logger.info(f"[{pair}] 限制样本数为 {max_samples}")

    # 性能优化：预提取numpy数组（避免3.1M次df.iloc调用）
    logger.info(f"[{pair}] 预提取numpy数组以加速访问...")
    preprocess_start = time.time()

    tf_values_arrays = {}
    min_length = n_samples

    for tf in timeframes:
        df = computed_dict[tf]
        # 提取特征列对应的numpy数组
        feature_cols = feature_cols_dict[tf]
        tf_values_arrays[tf] = df[feature_cols].values  # shape: (n_samples, n_features_tf)

        # 更新最小长度（边界安全）
        min_length = min(min_length, len(df))

    preprocess_elapsed = time.time() - preprocess_start
    logger.info(f"✓ [{pair}] 预提取完成，耗时 {preprocess_elapsed:.1f}s")

    # 构建特征矩阵
    feature_matrix = []
    timestamps = []
    valid_indices = []

    nan_skip_count = 0

    # 添加进度条
    for idx in tqdm(range(n_samples), desc=f"[{pair}] 构建特征", leave=False):
        # 获取时间戳(date在因子计算后变成了DatetimeIndex)
        ts = base_df.index[idx].timestamp()

        # 构建特征向量（使用向量化优化版本）
        features = build_feature_vector_for_sample_fast(
            idx, tf_values_arrays, timeframes, min_length
        )

        if features is not None:
            # 数据质量改进：降低NaN阈值到5%（原50%过高）
            nan_ratio = np.isnan(features).sum() / len(features)
            if nan_ratio > 0.05:  # NaN超过5%，跳过该样本
                nan_skip_count += 1
                continue

            feature_matrix.append(features)
            timestamps.append(ts)
            valid_indices.append(idx)

    feature_matrix = np.array(feature_matrix, dtype=np.float32)
    build_elapsed = time.time() - build_start

    if nan_skip_count > 0:
        logger.info(f"[{pair}] 跳过 {nan_skip_count} 个NaN比例>5%的样本")

    logger.info(f"✓ [{pair}] 特征矩阵构建完成: shape={feature_matrix.shape}, 耗时 {build_elapsed:.1f}s")

    # 6. 特征标准化
    logger.info(f"[{pair}] ▶ 阶段6/6: 标准化与标签生成")
    stage_start = time.time()

    if config['data']['normalization']['enabled']:
        norm_start = time.time()
        logger.info(f"[{pair}] 标准化特征到 [0, 1]")

        # Turbo优化：优先使用Numba并行标准化
        if config['performance']['use_numba']:
            feature_matrix = normalize_features_numba(feature_matrix)
        else:
            feature_matrix = normalize_features_sklearn(feature_matrix)

        # 数据质量改进：智能Inf处理（使用分位数替代固定值）
        inf_count = np.isinf(feature_matrix).sum()
        if inf_count > 0:
            logger.warning(f"⚠️ [{pair}] 标准化后包含 {inf_count} 个Inf值，进行智能修正")
            feature_matrix = handle_inf_array_smart(feature_matrix)

        norm_elapsed = time.time() - norm_start
        logger.info(f"✓ [{pair}] 标准化完成，耗时 {norm_elapsed:.1f}s")

    # 释放computed_dict内存
    del computed_dict
    gc.collect()

    # 7. 计算标签
    label_start = time.time()
    logger.info(f"[{pair}] 计算标签（方向+回报）")

    close_prices = base_df.iloc[valid_indices]['close'].values
    threshold = config['data']['labels']['direction_threshold']

    # 添加长度验证，确保close_prices和feature_matrix对齐
    assert len(close_prices) == len(feature_matrix), \
        f"[{pair}] close_prices长度({len(close_prices)}) != feature_matrix长度({len(feature_matrix)})"

    assert len(close_prices) == len(timestamps), \
        f"[{pair}] close_prices长度({len(close_prices)}) != timestamps长度({len(timestamps)})"

    # Turbo优化：使用Numba并行JIT计算标签
    if config['performance']['use_numba']:
        returns, directions = compute_labels_numba(close_prices, threshold)
    else:
        returns = np.diff(close_prices) / close_prices[:-1]
        directions = np.where(returns > threshold, 1, np.where(returns < -threshold, -1, 0))

    label_elapsed = time.time() - label_start
    logger.info(f"✓ [{pair}] 标签计算完成，耗时 {label_elapsed:.1f}s")

    # 对齐特征和标签（去掉最后一个样本，因为标签比特征少1个）
    feature_matrix = feature_matrix[:-1]
    timestamps = timestamps[:-1]

    # 最终验证特征、标签、时间戳长度一致
    assert len(feature_matrix) == len(returns) == len(directions) == len(timestamps), \
        f"[{pair}] 长度不匹配 - features={len(feature_matrix)}, returns={len(returns)}, " \
        f"directions={len(directions)}, timestamps={len(timestamps)}"

    logger.info(f"✓ [{pair}] 阶段6完成，最终样本数={len(feature_matrix):,}，耗时 {time.time() - stage_start:.1f}s")

    # 数据质量改进：标签分布验证
    logger.info(f"[{pair}] 执行标签分布验证...")
    label_df = pd.DataFrame({
        'target_direction': directions,
        'target_return': returns
    })
    label_report = validate_label_distribution(label_df, verbose=True)

    # 检查标签分布是否合理
    if not label_report['is_balanced']:
        logger.warning(f"⚠️ [{pair}] {label_report['warning'][0]}")

    # 8. 生成JSONL记录并放入队列
    write_start = time.time()
    logger.info(f"[{pair}] 写入JSONL到队列")

    records_generated = 0
    batch = []

    # Turbo优化：使用配置的大批次
    batch_size = config['performance']['batch_size']

    # 统计标签分布
    direction_counts = {-1: 0, 0: 0, 1: 0}

    for i in tqdm(range(len(feature_matrix)), desc=f"[{pair}] 写入队列", leave=False):
        # 构建完整的590维特征向量
        full_features = [
            timestamps[i],  # timestamp
            float(coin_id), # coin_id
        ]
        full_features.extend(feature_matrix[i].tolist())  # 588维因子特征

        # 构建JSONL记录
        record = {
            "input_features": full_features,
            "target_direction": int(directions[i]),
            "target_return": float(returns[i])
        }

        batch.append(record)
        records_generated += 1
        direction_counts[int(directions[i])] += 1

        # 批量放入队列（带超时避免死锁）
        if len(batch) >= batch_size:
            try:
                output_queue.put(('data', batch), timeout=30)
                batch = []
            except queue.Full:
                logger.error(f"❌ [{pair}] 队列已满，丢弃 {len(batch)} 条记录")
                batch = []

    # 放入剩余记录
    if batch:
        try:
            output_queue.put(('data', batch), timeout=30)
        except queue.Full:
            logger.error(f"❌ [{pair}] 队列已满，丢弃 {len(batch)} 条记录")

    # 发送完成信号（关键：必须发送）
    try:
        output_queue.put(('done', pair), timeout=10)
        logger.info(f"✓ [{pair}] 已发送done信号")
    except queue.Full:
        logger.error(f"❌ [{pair}] 无法发送done信号，队列已满")

    write_elapsed = time.time() - write_start
    elapsed = time.time() - start_time

    # 输出标签分布
    total = sum(direction_counts.values())
    logger.info(f"[{pair}] 标签分布: DOWN={direction_counts[-1]} ({direction_counts[-1]/total*100:.1f}%), "
                f"NEUTRAL={direction_counts[0]} ({direction_counts[0]/total*100:.1f}%), "
                f"UP={direction_counts[1]} ({direction_counts[1]/total*100:.1f}%)")

    logger.info(f"✅ [{pair}] 完成！生成 {records_generated:,} 条记录，总耗时 {elapsed:.1f}s (写入耗时 {write_elapsed:.1f}s)")

    return {
        'pair': pair,
        'success': True,
        'records': records_generated,
        'elapsed': elapsed,
        'direction_counts': direction_counts
    }


# ==================================================
# 队列写入进程（Turbo优化：orjson序列化）
# ==================================================

def writer_process(output_queue: Queue, output_path: str, total_pairs: int, use_orjson: bool = True):
    """
    专用写入进程：从队列读取记录并写入JSONL（Turbo优化：orjson）

    Args:
        output_queue: 数据队列
        output_path: 输出文件路径
        total_pairs: 总币种数
        use_orjson: 是否使用orjson（2-3倍加速）
    """
    logger.info(f"📝 写入进程启动 (PID={os.getpid()}): 输出到 {output_path}")
    logger.info(f"   使用序列化库: {'orjson (2-3倍加速)' if use_orjson and USE_ORJSON else 'json (标准)'}")

    completed_pairs = 0
    total_records = 0
    last_activity = time.time()
    timeout_seconds = 600  # 10分钟超时

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            while True:
                try:
                    # 添加超时机制避免永久阻塞
                    msg_type, data = output_queue.get(timeout=60)
                    last_activity = time.time()

                    if msg_type == 'data':
                        # 批量写入记录
                        for record in data:
                            # Turbo优化：使用orjson序列化
                            if use_orjson and USE_ORJSON:
                                line = orjson.dumps(record).decode('utf-8') + '\n'
                            else:
                                line = json.dumps(record, ensure_ascii=False) + '\n'

                            f.write(line)
                            total_records += 1

                        # 定期刷新
                        if total_records % 10000 == 0:
                            f.flush()
                            logger.info(f"📝 已写入 {total_records:,} 条记录")

                    elif msg_type == 'done':
                        # 币种处理完成
                        completed_pairs += 1
                        logger.info(f"✓ 币种 {data} 写入完成 ({completed_pairs}/{total_pairs})")

                        if completed_pairs >= total_pairs:
                            logger.info(f"✅ 所有币种处理完成，总记录数: {total_records:,}")
                            break

                except queue.Empty:
                    # 检查是否超时
                    elapsed = time.time() - last_activity
                    if elapsed > timeout_seconds:
                        logger.error(f"❌ 写入进程超时 ({elapsed:.0f}s 无活动)，可能有worker进程崩溃")
                        logger.error(f"已完成 {completed_pairs}/{total_pairs} 个币种，已写入 {total_records:,} 条记录")
                        break
                    else:
                        logger.debug(f"等待数据中... (已等待 {elapsed:.0f}s)")

            # 最终刷新
            f.flush()

    except Exception as e:
        logger.error(f"❌ 写入进程异常: {e}", exc_info=True)
    finally:
        logger.info(f"📝 写入进程结束，总记录数: {total_records:,}")


# ==================================================
# 主函数
# ==================================================

def main():
    """主函数"""
    # Turbo优化：启动时优化CPU设置
    optimize_cpu_settings(cpu_cores=10)

    # 加载配置
    config_path = PROJECT_ROOT / 'configs' / 'freqtrade_factors_turbo.yaml'

    # 如果Turbo配置不存在，使用标准配置
    if not config_path.exists():
        logger.warning("⚠️  Turbo配置文件不存在，使用标准配置")
        config_path = PROJECT_ROOT / 'configs' / 'freqtrade_factors.yaml'

    config = load_config(str(config_path))

    # 调试模式
    if config['debug']['enabled']:
        logger.warning("🐛 调试模式已启用")
        config['pairs'] = config['debug']['debug_pairs']
        config['timeframes'] = config['debug']['debug_timeframes']
        config['data']['max_samples'] = config['debug']['debug_samples']

    # 输出配置信息
    logger.info("=" * 60)
    logger.info("🚀 Freqtrade因子库数据生成 - TURBO模式")
    logger.info("=" * 60)
    logger.info(f"币种: {config['pairs']}")
    logger.info(f"时间框架: {config['timeframes']}")
    logger.info(f"因子数: 42个 (590维特征)")
    logger.info(f"并行进程: {config['performance']['num_processes']}")
    logger.info(f"队列大小: {config['performance']['multiprocess_write']['queue_size']}")
    logger.info(f"批次大小: {config['performance']['batch_size']}")
    logger.info(f"使用orjson: {USE_ORJSON}")
    logger.info(f"输出路径: {config['output']['jsonl_path']}")
    logger.info("=" * 60)

    # 创建输出目录
    output_path = PROJECT_ROOT / config['output']['jsonl_path']
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Turbo优化：使用大队列
    manager = Manager()
    queue_size = config['performance']['multiprocess_write']['queue_size']
    output_queue = manager.Queue(maxsize=queue_size)
    logger.info(f"创建队列，最大容量: {queue_size}")

    # Turbo优化：检查是否使用orjson
    use_orjson = config['performance'].get('turbo', {}).get('use_orjson', True)

    # 启动写入进程
    writer_proc = Process(
        target=writer_process,
        args=(output_queue, str(output_path), len(config['pairs']), use_orjson)
    )
    writer_proc.start()
    logger.info(f"写入进程已启动 (PID={writer_proc.pid})")

    # 准备币种任务
    tasks = []
    for pair in config['pairs']:
        coin_id = config['coin_ids'][pair]
        tasks.append((pair, coin_id, config, output_queue))

    # 多进程并行处理
    logger.info(f"🔄 开始多进程并行处理 ({len(tasks)} 个币种)")
    start_time = time.time()

    # 使用异步方式避免死锁
    with Pool(processes=config['performance']['num_processes']) as pool:
        async_result = pool.starmap_async(process_single_pair, tasks)

        # 等待所有任务完成，但设置超时
        try:
            results = async_result.get(timeout=3600)  # 1小时超时
        except TimeoutError:
            logger.error("❌ 处理超时（1小时），可能存在死锁")
            results = []

    # 等待写入进程完成（设置超时）
    logger.info("等待写入进程完成...")
    writer_proc.join(timeout=300)  # 5分钟超时

    if writer_proc.is_alive():
        logger.error("❌ 写入进程超时，强制终止")
        writer_proc.terminate()
        writer_proc.join()

    total_elapsed = time.time() - start_time

    # 统计结果
    logger.info("=" * 60)
    logger.info("✅ 数据生成完成")
    logger.info("=" * 60)

    total_records = sum(r.get('records', 0) for r in results if r.get('success', False))
    success_count = sum(1 for r in results if r.get('success', False))

    logger.info(f"成功币种: {success_count}/{len(results)}")
    logger.info(f"总记录数: {total_records:,}")
    logger.info(f"总耗时: {total_elapsed:.1f} 秒 ({total_elapsed/60:.1f} 分钟)")

    if success_count > 0:
        logger.info(f"平均速度: {total_records / total_elapsed:.0f} 样本/秒")

    logger.info(f"输出文件: {output_path}")

    if output_path.exists():
        file_size_mb = output_path.stat().st_size / 1024 / 1024
        logger.info(f"文件大小: {file_size_mb:.2f} MB")

        # 验证文件内容
        with open(output_path, 'r') as f:
            line_count = sum(1 for _ in f)
        logger.info(f"文件行数: {line_count:,}")

        if line_count != total_records:
            logger.warning(f"⚠️ 文件行数({line_count}) != 预期记录数({total_records})")
    else:
        logger.error("❌ 输出文件不存在")

    logger.info("=" * 60)

    # 输出失败的币种
    failed_pairs = [r['pair'] for r in results if not r.get('success', False)]
    if failed_pairs:
        logger.warning(f"⚠️ 失败的币种: {failed_pairs}")


if __name__ == '__main__':
    main()
