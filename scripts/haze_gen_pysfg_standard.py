#!/usr/bin/env python3
"""
📊 pySFG因子库数据生成脚本 - 生产版

生成适配Lag-Llama训练的405维特征JSONL数据。

特征空间：
- 元数据: timestamp + coin_id = 2维
- 因子特征: 13时间框架 × 31维/时间框架 = 403维
- 总计: 405维（包含1w周线时间框架）

时间框架（13个）：
1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w

数据流程：
1. 加载OHLCV数据（MultiTimeframeDataLoader）
2. 时间对齐（对齐到5m基准）
3. 计算10个pySFG指标（每TF 31维）
4. 特征标准化（MinMaxScaler，每币种独立）
5. 标签计算（Numba JIT加速）
6. JSONL序列化（多进程队列写入）

pySFG指标对比Freqtrade：
- 指标数：10个 vs 42个 (减少76%)
- 特征维度：405维 vs 590维 (减少31%)
- 信息密度：更高 (KNN机器学习 + ICT市场结构理论)

性能优化（80GB内存 + 12核心）：
✅ 多进程并行处理（8个币种并行）
✅ 超大批次（70000）+ 超大队列（700）
✅ Numba JIT加速（parallel + fastmath）
✅ orjson序列化（15-20%加速）
✅ 激进GC（及时释放内存）
✅ 数据质量控制（NaN/Inf处理、标签验证）
✅ 详细日志与进度显示

Author: HazeTrade Team
Date: 2026-01-19
Version: Production 1.0 (80GB + 12核心)
"""

import gc
import json
import logging
import os
import queue
import signal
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

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.factors.pysfg_registry import get_registry, compute_all_timeframes

# 性能优化模块
from haze.utils.performance_optimizer import (
    PerformanceOptimizer,
    optimize_for_datagen
)

# 数据质量验证模块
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
# 进程管理（主进程kill时自动清理所有子进程）
# ==================================================

# 全局进程列表（用于信号处理器清理）
_child_processes = []


def cleanup_child_processes():
    """清理所有子进程（包括Pool的worker进程）"""
    import psutil

    current_pid = os.getpid()
    logger.info(f"🔴 开始清理子进程（主进程PID={current_pid}）...")

    # 1. 清理已注册的子进程（writer进程等）
    if _child_processes:
        logger.info(f"   清理 {len(_child_processes)} 个已注册进程...")
        for proc in _child_processes:
            try:
                if proc.is_alive():
                    logger.info(f"   终止进程 PID={proc.pid}")
                    proc.terminate()
            except Exception as e:
                logger.error(f"   终止进程失败: {e}")

    # 2. 清理所有Python子进程（包括Pool的worker）
    try:
        current_process = psutil.Process(current_pid)
        children = current_process.children(recursive=True)

        if children:
            logger.info(f"   检测到 {len(children)} 个子进程，正在终止...")
            for child in children:
                try:
                    logger.info(f"   终止子进程 PID={child.pid} ({child.name()})")
                    child.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                    logger.debug(f"   跳过进程 {child.pid}: {e}")

            # 等待进程终止
            gone, alive = psutil.wait_procs(children, timeout=3)

            # 强制kill未终止的进程
            if alive:
                logger.warning(f"   {len(alive)} 个进程未终止，强制kill...")
                for child in alive:
                    try:
                        logger.warning(f"   强制kill PID={child.pid}")
                        child.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
    except Exception as e:
        logger.error(f"   清理子进程异常: {e}")

    logger.info("✅ 子进程清理完成")


def signal_handler(signum, frame):
    """信号处理器：主进程收到SIGINT/SIGTERM时清理所有子进程"""
    signal_name = 'SIGINT' if signum == signal.SIGINT else 'SIGTERM'
    logger.info(f"\n🛑 收到信号 {signal_name}，正在清理子进程...")

    cleanup_child_processes()

    logger.info(f"🛑 主进程退出")
    sys.exit(0)


# 注册信号处理器
signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
signal.signal(signal.SIGTERM, signal_handler)  # kill命令


def get_memory_usage_mb() -> float:
    """获取当前进程内存使用量（MB）"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def send_done_signal(output_queue: Queue, pair: str) -> None:
    """
    发送done信号到队列（防死锁）

    Args:
        output_queue: 输出队列
        pair: 币种对名称
    """
    try:
        output_queue.put(('done', pair), timeout=5)
    except queue.Full:
        logger.error(f"[{pair}] 队列已满，无法发送done信号")


# ==================================================
# Numba加速函数
# ==================================================

@jit(nopython=True, parallel=True, cache=True, fastmath=True)
def compute_labels_numba(close_prices: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用Numba JIT加速标签计算（parallel + fastmath）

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
def _normalize_features_numba_impl(features: np.ndarray) -> np.ndarray:
    """
    Numba JIT内部实现：MinMax标准化（parallel + fastmath）

    Args:
        features: 特征数组 (n_samples, n_features)，必须是2D数组

    Returns:
        normalized: 标准化后的特征 (n_samples, n_features)

    Note:
        此函数由normalize_features_numba()调用，调用方已确保features是2D数组。
        直接使用shape[0]和shape[1]访问维度，避免tuple unpacking的Numba类型推断问题。
    """
    # 直接访问shape的索引（避免tuple unpacking导致的Numba类型推断错误）
    n_samples = features.shape[0]
    n_features = features.shape[1]
    normalized = np.zeros((n_samples, n_features), dtype=np.float64)

    # 并行处理每个特征列
    for j in prange(n_features):
        col = features[:, j]

        # 跳过全NaN列
        if np.all(np.isnan(col)):
            for i in range(n_samples):
                normalized[i, j] = col[i]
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


def normalize_features_numba(features: np.ndarray) -> np.ndarray:
    """
    使用Numba JIT加速MinMax标准化（安全包装器）

    此函数在调用Numba JIT实现前进行必要的类型检查和转换，
    确保传入Numba的数组是正确的2D float64数组。

    Args:
        features: 特征数组 (n_samples, n_features)

    Returns:
        normalized: 标准化后的特征 (n_samples, n_features)

    Raises:
        ValueError: 如果features不是2D数组或为空
    """
    # 确保是numpy数组
    if not isinstance(features, np.ndarray):
        features = np.asarray(features)

    # 确保是2D数组
    if features.ndim == 1:
        # 将1D数组转换为2D（1行N列）
        features = features.reshape(1, -1)
        logger.warning(f"normalize_features_numba: 1D数组自动转换为2D shape={features.shape}")
    elif features.ndim != 2:
        raise ValueError(f"normalize_features_numba: 期望2D数组，得到{features.ndim}D数组")

    # 确保非空
    if features.size == 0:
        raise ValueError("normalize_features_numba: 空数组不能标准化")

    # 确保是float64类型（Numba最佳性能）
    if features.dtype != np.float64:
        features = features.astype(np.float64)

    # 确保C连续（Numba访问更快）
    if not features.flags['C_CONTIGUOUS']:
        features = np.ascontiguousarray(features)

    # 调用Numba JIT实现
    try:
        return _normalize_features_numba_impl(features)
    except Exception as e:
        # 如果Numba编译失败，回退到sklearn
        logger.warning(f"Numba JIT编译失败，回退到sklearn: {e}")
        scaler = MinMaxScaler(feature_range=(0, 1))
        return scaler.fit_transform(features)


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


def count_max_consecutive_nan_vectorized(col_data: np.ndarray) -> int:
    """
    向量化计算单列的最长连续NaN序列（V2性能优化）

    算法：
    1. 获取NaN布尔mask
    2. 在首尾添加False，确保边界检测
    3. 使用np.diff找到True→False和False→True的变化点
    4. 计算每个连续True序列的长度

    性能：O(n)向量化操作，比Python双层循环快100倍

    参数：
        col_data: 单列特征数据（1D numpy array）

    返回：
        最长连续NaN的数量
    """
    is_nan = np.isnan(col_data)

    # 边界情况1：无NaN
    if not is_nan.any():
        return 0

    # 边界情况2：全NaN
    if is_nan.all():
        return len(is_nan)

    # 在首尾添加False，确保边界检测（避免首尾是NaN时的边界问题）
    padded = np.concatenate(([False], is_nan, [False]))

    # 找到变化点：False→True (NaN开始) 和 True→False (NaN结束)
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]   # NaN序列开始位置索引
    ends = np.where(diff == -1)[0]    # NaN序列结束位置索引

    # 计算每个连续NaN序列的长度
    lengths = ends - starts

    return int(lengths.max()) if len(lengths) > 0 else 0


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
# 特征提取
# ==================================================

def extract_feature_columns(df: pd.DataFrame, timeframe: str) -> List[str]:
    """
    提取pySFG指标特征列（排除OHLCV、date和timestamp）

    Args:
        df: 包含指标的DataFrame
        timeframe: 时间框架

    Returns:
        特征列名列表
    """
    # 排除OHLCV和时间列（兼容date和timestamp两种格式）
    exclude_cols = {'open', 'high', 'low', 'close', 'volume', 'date', 'timestamp'}
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


def build_feature_vector_for_sample_fast(
    idx: int,
    tf_values_arrays: Dict[str, np.ndarray],
    timeframes: List[str],
    min_length: int
) -> Optional[np.ndarray]:
    """
    为单个样本构建多维特征向量（向量化优化版本）

    维度计算: 时间框架数 × 31维/时间框架
    - 示例: 13个时间框架 → 13 × 31 = 403维特征

    性能优化:
    - 使用预提取的numpy数组，避免重复的df.iloc[idx]调用
    - 直接numpy数组索引，C级别速度（比pandas iloc快50-100倍）
    - 使用np.concatenate替代list.extend，减少内存分配

    Args:
        idx: 样本索引
        tf_values_arrays: 预提取的numpy数组字典 {tf: np.ndarray (n_samples, n_features)}
        timeframes: 时间框架列表
        min_length: 最小样本长度（用于边界检查）

    Returns:
        特征向量（维度=len(timeframes)×31）或 None（如果索引越界）
    """
    if idx >= min_length:
        return None

    # 使用np.concatenate替代list.extend（减少内存分配开销）
    tf_slices = [tf_values_arrays[tf][idx] for tf in timeframes]
    return np.concatenate(tf_slices).astype(np.float32)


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
        send_done_signal(output_queue, pair)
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
    mem_before_load = get_memory_usage_mb()

    loader = MultiTimeframeDataLoader()
    datadir = Path(config['data']['datadir'])

    # 验证数据目录是否存在
    if not datadir.exists():
        logger.error(f"❌ [{pair}] 数据目录不存在: {datadir}")
        send_done_signal(output_queue, pair)
        return {'pair': pair, 'success': False, 'error': 'datadir_not_found', 'records': 0, 'elapsed': time.time() - start_time}

    timeframes = config['timeframes']

    logger.info(f"[{pair}] 加载 {len(timeframes)} 个时间框架数据")

    tf_data_dict = {}
    failed_tfs = []
    total_bars = 0
    for tf in tqdm(timeframes, desc=f"[{pair}] 加载TF", leave=False, ncols=80):
        df = loader.load_single_timeframe(
            pair=pair,
            timeframe=tf,
            datadir=datadir,
            start_date=config['data']['date_range'].get('start'),
            end_date=config['data']['date_range'].get('end')
        )

        if df is not None:
            tf_data_dict[tf] = df
            total_bars += len(df)
            logger.debug(f"  [{pair}] {tf}: {len(df):,} 根K线")
        else:
            logger.warning(f"⚠️ [{pair}] {tf}: 数据加载失败，跳过此时间框架")
            failed_tfs.append(tf)

    # 只要有至少一半的时间框架成功，就继续处理
    if len(tf_data_dict) < len(timeframes) // 2:
        logger.error(f"❌ [{pair}] 成功加载的时间框架过少 ({len(tf_data_dict)}/{len(timeframes)})")
        send_done_signal(output_queue, pair)
        return {'pair': pair, 'success': False, 'error': 'data_load_failed', 'records': 0, 'elapsed': time.time() - start_time}

    if failed_tfs:
        logger.info(f"ℹ️ [{pair}] 跳过的时间框架: {failed_tfs}")

    load_elapsed = time.time() - stage_start
    mem_after_load = get_memory_usage_mb()
    load_throughput = total_bars / load_elapsed if load_elapsed > 0 else 0
    logger.info(f"✓ [{pair}] 加载完成 {len(tf_data_dict)}/{len(timeframes)} 个TF，总计 {total_bars:,} 根K线，耗时 {load_elapsed:.1f}s, 速度: {load_throughput:.0f} K线/秒, 内存增量: {mem_after_load - mem_before_load:.1f}MB")

    # 2. 时间对齐
    logger.info(f"[{pair}] ▶ 阶段2/6: 时间对齐")
    stage_start = time.time()

    base_tf = config['base_timeframe']
    aligned_dict = loader.align_timeframes(tf_data_dict)

    # 检查基准时间框架是否存在
    if base_tf not in aligned_dict:
        logger.error(f"❌ [{pair}] 基准时间框架 {base_tf} 在对齐后的数据中不存在")
        send_done_signal(output_queue, pair)
        return {'pair': pair, 'success': False, 'error': 'base_tf_missing', 'records': 0, 'elapsed': time.time() - start_time}

    # 检查对齐后的长度
    lengths = {tf: len(df) for tf, df in aligned_dict.items()}
    logger.info(f"✓ [{pair}] 对齐完成，长度 = {lengths}, 耗时 {time.time() - stage_start:.1f}s")

    # 3. 计算pySFG指标（启用KNN批量优化）
    logger.info(f"[{pair}] ▶ 阶段3/6: 计算10个pySFG指标（KNN批量优化）")
    stage_start = time.time()
    mem_before_pysfg = get_memory_usage_mb()

    registry = get_registry()

    # 构建启用的指标列表
    enabled_indicators = []
    for category, cat_config in config['factors'].items():
        if cat_config['enabled']:
            enabled_indicators.extend(cat_config['indicators'])

    # ⚡ KNN批量优化：检测KNN指标并记录优化策略
    knn_indicators = {'ai_supertrend', 'ai_momentum_index', 'atr2_signals'}
    enabled_knn = knn_indicators.intersection(enabled_indicators)

    logger.info(f"[{pair}] 启用指标: {len(enabled_indicators)}个 ({', '.join(enabled_indicators)})")

    if enabled_knn:
        logger.info(f"[{pair}] 🚀 检测到 {len(enabled_knn)} 个KNN指标: {', '.join(enabled_knn)}")
        logger.info(f"[{pair}] 💡 KNN批量优化已启用:")
        logger.info(f"[{pair}]    - 移除超时限制（允许长时间计算）")
        logger.info(f"[{pair}]    - 13个时间框架串行计算（保证内存稳定）")
        logger.info(f"[{pair}]    - 详细进度监控（实时显示指标计算状态）")
        logger.info(f"[{pair}]    - 预计耗时: {len(enabled_knn) * 13 * 2:.0f}-{len(enabled_knn) * 13 * 3:.0f}分钟（取决于数据量）")

    # 使用pySFG注册中心计算所有指标（内部有多层进度条）
    computed_dict = compute_all_timeframes(
        aligned_dict=aligned_dict,
        registry=registry,
        enabled_indicators=enabled_indicators,
        params_dict=None,  # 使用默认参数
        show_progress=True,
        pair=pair
    )

    # 检查基准时间框架是否在computed_dict中
    if base_tf not in computed_dict:
        logger.error(f"❌ [{pair}] 基准时间框架 {base_tf} 在计算后的数据中不存在")
        send_done_signal(output_queue, pair)
        return {'pair': pair, 'success': False, 'error': 'base_tf_missing_after_compute', 'records': 0, 'elapsed': time.time() - start_time}

    pysfg_elapsed = time.time() - stage_start
    mem_after_pysfg = get_memory_usage_mb()
    # 计算指标计算速度（指标×TF /秒）
    total_computations = len(enabled_indicators) * len(computed_dict)
    pysfg_throughput = total_computations / pysfg_elapsed if pysfg_elapsed > 0 else 0
    logger.info(f"✓ [{pair}] pySFG指标计算完成，耗时 {pysfg_elapsed:.1f}s, 速度: {pysfg_throughput:.1f} 指标×TF/秒, 内存增量: {mem_after_pysfg - mem_before_pysfg:.1f}MB")

    # 释放原始数据并执行GC
    del aligned_dict, tf_data_dict

    # 读取GC配置参数
    gc_enabled = config['performance']['memory'].get('gc_enabled', True)
    aggressive_gc = config['performance']['turbo'].get('aggressive_gc', False)

    if gc_enabled:
        # GC一次调用即可处理循环引用，多次调用无额外收益
        gc.collect()

    # 4. 提取特征列
    logger.info(f"[{pair}] ▶ 阶段4/6: 提取特征列")
    stage_start = time.time()

    feature_cols_dict = {}
    total_dims = 0
    # ✅ 使用实际加载的时间框架，而不是配置中的完整列表（避免KeyError）
    for tf in computed_dict.keys():
        cols = extract_feature_columns(computed_dict[tf], tf)
        feature_cols_dict[tf] = cols
        total_dims += len(cols)
        logger.debug(f"[{pair}] {tf}: {len(cols)} 维特征 ({', '.join(cols[:3])}...)" if len(cols) > 3 else f"[{pair}] {tf}: {len(cols)} 维特征")

    # ✅ 维度验证（可通过配置禁用）
    if config['output']['validation'].get('enabled', True) and config['output']['validation'].get('check_dimensions', True):
        config_expected_dims = config['output']['validation']['expected_dimensions'] - 2  # 减去元数据（timestamp + coin_id）
        if total_dims != config_expected_dims:
            logger.error(f"❌ [{pair}] 维度不匹配: {total_dims} != {config_expected_dims} (配置期望: {config['output']['validation']['expected_dimensions']}维总计 - 2元数据)")
            send_done_signal(output_queue, pair)
            return {'pair': pair, 'success': False, 'error': 'dimension_mismatch', 'records': 0, 'elapsed': time.time() - start_time}

        logger.info(f"✓ [{pair}] 维度验证通过: {total_dims}维（期望{config_expected_dims}维=13TF×205维）")
    else:
        logger.info(f"ℹ️ [{pair}] 维度验证已禁用，当前维度: {total_dims}")

    extract_elapsed = time.time() - stage_start
    logger.info(f"✓ [{pair}] 特征列提取完成，总维度={total_dims}，{len(computed_dict)}个TF，耗时 {extract_elapsed:.1f}s")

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

    # 性能优化：向量化特征构建（可通过配置控制）
    vectorize_enabled = config['performance']['turbo'].get('vectorize_features', True)
    if vectorize_enabled:
        logger.info(f"[{pair}] 使用向量化特征构建（预提取numpy数组以加速访问）")
    else:
        logger.warning(f"⚠️ [{pair}] 向量化特征构建已禁用，性能将降低50-100倍（不推荐）")
        # 注意：当前实现强制使用向量化，因为非向量化版本已被移除（性能过低）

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

    # 数据质量阈值（从配置读取）
    sample_nan_threshold = config['data']['quality_control'].get('sample_nan_threshold', 0.05)

    # GC间隔配置（每N个样本执行一次GC）
    gc_interval = config['performance']['memory'].get('gc_interval', 4)
    # 将gc_interval转换为样本数（1表示每1000样本，4表示每4000样本）
    gc_sample_interval = gc_interval * 1000

    # ✅ 防御性检查：确保gc_sample_interval不为0（避免除零错误）
    if gc_sample_interval <= 0:
        logger.warning(f"⚠️ [{pair}] gc_interval={gc_interval}无效（必须>0），已重置为默认值4")
        gc_sample_interval = 4000  # 重置为默认4000样本

    # 添加进度条
    for idx in tqdm(range(n_samples), desc=f"[{pair}] 构建特征", leave=False):
        # 获取时间戳(date在指标计算后变成了DatetimeIndex)
        ts = base_df.index[idx].timestamp()

        # 构建特征向量（使用向量化优化版本）
        features = build_feature_vector_for_sample_fast(
            idx, tf_values_arrays, timeframes, min_length
        )

        if features is not None:
            # 数据质量改进：降低NaN阈值到5%（原50%过高）
            nan_ratio = np.isnan(features).sum() / len(features)
            if nan_ratio > sample_nan_threshold:  # NaN超过阈值，跳过该样本
                nan_skip_count += 1
                continue

            feature_matrix.append(features)
            timestamps.append(ts)
            valid_indices.append(idx)

        # 定期执行GC（根据gc_interval配置）
        if gc_enabled and idx > 0 and idx % gc_sample_interval == 0:
            gc.collect()

    # 构建numpy数组（确保始终为2D）
    if len(feature_matrix) == 0:
        # 特征矩阵为空：所有样本都被过滤掉了
        logger.error(f"❌ [{pair}] 特征矩阵为空！所有 {n_samples} 个样本都被NaN过滤（阈值{sample_nan_threshold*100:.1f}%）")
        logger.error(f"   可能原因：1) 数据源缺失 2) 指标计算失败 3) 时间对齐问题")
        send_done_signal(output_queue, pair)
        return {'pair': pair, 'success': False, 'error': 'empty_feature_matrix', 'records': 0, 'elapsed': time.time() - start_time}

    # 使用np.vstack确保始终为2D数组（即使只有一个样本）
    feature_matrix = np.vstack(feature_matrix).astype(np.float32)
    build_elapsed = time.time() - build_start

    # 计算构建吞吐量
    valid_samples = len(feature_matrix)
    build_throughput = valid_samples / build_elapsed if build_elapsed > 0 else 0

    if nan_skip_count > 0:
        skip_ratio = nan_skip_count / n_samples * 100
        logger.info(f"[{pair}] 跳过 {nan_skip_count} 个NaN比例>{sample_nan_threshold*100:.1f}%的样本 ({skip_ratio:.1f}%被过滤)")

    logger.info(f"✓ [{pair}] 特征矩阵构建完成: shape={feature_matrix.shape} ({valid_samples:,}样本 × {total_dims}维), 耗时 {build_elapsed:.1f}s, 速度: {build_throughput:.0f} 样本/秒")

    # ✅ Per-column NaN检测（新增优化）
    per_column_nan_threshold = config['data']['quality_control'].get('per_column_nan_threshold', 0.10)
    if feature_matrix.size > 0:  # 确保矩阵不为空
        # 计算每列的NaN比例
        nan_per_column = np.isnan(feature_matrix).sum(axis=0) / feature_matrix.shape[0]
        bad_columns = np.where(nan_per_column > per_column_nan_threshold)[0]

        if len(bad_columns) > 0:
            max_nan_ratio = nan_per_column[bad_columns].max()
            logger.warning(
                f"⚠️ [{pair}] 发现 {len(bad_columns)} 列NaN比例>{per_column_nan_threshold*100:.1f}% "
                f"(最高{max_nan_ratio*100:.1f}%)，这可能影响模型训练质量"
            )
            # 记录问题列的索引（用于调试）
            if len(bad_columns) <= 10:
                logger.debug(f"[{pair}] 问题列索引: {bad_columns.tolist()}")
        else:
            logger.debug(f"✓ [{pair}] Per-column NaN检测通过: 所有列NaN比例<={per_column_nan_threshold*100:.1f}%")

    # ✅ Max consecutive NaN检测（V2向量化优化：100倍加速）
    max_consecutive_nan = config['data']['quality_control'].get('max_consecutive_nan', 20)
    if feature_matrix.size > 0 and feature_matrix.shape[0] > 0:
        # 向量化检测每列的最长连续NaN序列
        max_consecutive_found = 0
        problem_col = -1

        # 遍历每列（外层循环保留，内层向量化）
        for col_idx in range(feature_matrix.shape[1]):
            # ⚡ 使用向量化函数替代Python双层循环（100倍加速）
            max_in_col = count_max_consecutive_nan_vectorized(feature_matrix[:, col_idx])

            if max_in_col > max_consecutive_found:
                max_consecutive_found = max_in_col
                problem_col = col_idx

        if max_consecutive_found > max_consecutive_nan:
            logger.warning(
                f"⚠️ [{pair}] 发现连续NaN序列过长: {max_consecutive_found}个连续NaN "
                f"(阈值{max_consecutive_nan})，列索引{problem_col}，可能存在数据断点"
            )
        else:
            logger.debug(f"✓ [{pair}] Consecutive NaN检测通过: 最长连续NaN={max_consecutive_found}<={max_consecutive_nan}")

    # 6. 特征标准化
    logger.info(f"[{pair}] ▶ 阶段6/6: 标准化与标签生成")
    stage_start = time.time()
    mem_before_norm = get_memory_usage_mb()

    if config['data']['normalization']['enabled']:
        norm_start = time.time()
        logger.info(f"[{pair}] 标准化特征到 [0, 1] (shape={feature_matrix.shape}, 总元素={feature_matrix.size:,})")

        # ✅ Shape验证：确保是2维数组（Numba要求）
        if feature_matrix.ndim != 2:
            logger.error(f"❌ [{pair}] feature_matrix维度错误: {feature_matrix.ndim}D (期望2D), shape={feature_matrix.shape}")
            if feature_matrix.ndim == 1:
                # 尝试reshape成2D（1个样本）
                feature_matrix = feature_matrix.reshape(1, -1)
                logger.warning(f"⚠️ [{pair}] 已将1D数组reshape为2D: {feature_matrix.shape}")
            else:
                # 维度异常，跳过该币种
                send_done_signal(output_queue, pair)
                return {'pair': pair, 'success': False, 'error': 'invalid_feature_matrix_shape', 'records': 0, 'elapsed': time.time() - start_time}

        # 确保至少有1个样本（避免空矩阵）
        if feature_matrix.shape[0] == 0:
            logger.error(f"❌ [{pair}] feature_matrix为空: shape={feature_matrix.shape}")
            send_done_signal(output_queue, pair)
            return {'pair': pair, 'success': False, 'error': 'empty_feature_matrix', 'records': 0, 'elapsed': time.time() - start_time}

        # 使用Numba或sklearn标准化
        method = "Numba JIT" if config['performance']['use_numba'] else "sklearn"
        logger.debug(f"[{pair}] 使用{method}标准化...")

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
        # 计算标准化吞吐量（元素/秒）
        norm_throughput = feature_matrix.size / norm_elapsed if norm_elapsed > 0 else 0
        mem_after_norm = get_memory_usage_mb()
        logger.info(f"✓ [{pair}] 标准化完成，耗时 {norm_elapsed:.1f}s, 速度: {norm_throughput/1e6:.1f}M 元素/秒, 内存增量: {mem_after_norm - mem_before_norm:.1f}MB")

    # 释放computed_dict内存并执行GC
    del computed_dict

    if gc_enabled:
        gc.collect()

    # 7. 计算标签
    label_start = time.time()
    logger.info(f"[{pair}] 计算标签（方向+回报, threshold={threshold:.2%}）")

    close_prices = base_df.iloc[valid_indices]['close'].values
    threshold = config['data']['labels']['direction_threshold']

    # 添加长度验证，确保close_prices和feature_matrix对齐
    assert len(close_prices) == len(feature_matrix), \
        f"[{pair}] close_prices长度({len(close_prices)}) != feature_matrix长度({len(feature_matrix)})"

    assert len(close_prices) == len(timestamps), \
        f"[{pair}] close_prices长度({len(close_prices)}) != timestamps长度({len(timestamps)})"

    # 使用Numba或numpy计算标签
    method = "Numba JIT (parallel)" if config['performance']['use_numba'] else "numpy"
    logger.debug(f"[{pair}] 使用{method}计算标签...")

    if config['performance']['use_numba']:
        returns, directions = compute_labels_numba(close_prices, threshold)
    else:
        returns = np.diff(close_prices) / close_prices[:-1]
        directions = np.where(returns > threshold, 1, np.where(returns < -threshold, -1, 0))

    label_elapsed = time.time() - label_start
    # 计算标签计算吞吐量（样本/秒）
    label_throughput = len(close_prices) / label_elapsed if label_elapsed > 0 else 0
    logger.info(f"✓ [{pair}] 标签计算完成，耗时 {label_elapsed:.1f}s, 速度: {label_throughput:.0f} 样本/秒")

    # 对齐特征和标签（去掉最后一个样本，因为标签比特征少1个）
    feature_matrix = feature_matrix[:-1]
    timestamps = timestamps[:-1]

    # 最终验证特征、标签、时间戳长度一致
    assert len(feature_matrix) == len(returns) == len(directions) == len(timestamps), \
        f"[{pair}] 长度不匹配 - features={len(feature_matrix)}, returns={len(returns)}, " \
        f"directions={len(directions)}, timestamps={len(timestamps)}"

    logger.info(f"✓ [{pair}] 阶段6完成，最终样本数={len(feature_matrix):,}，耗时 {time.time() - stage_start:.1f}s")

    # 数据质量改进：标签分布验证（可通过配置禁用）
    if config['output']['validation'].get('enabled', True) and config['output']['validation'].get('check_label_distribution', True):
        logger.info(f"[{pair}] 执行标签分布验证...")
        label_df = pd.DataFrame({
            'target_direction': directions,
            'target_return': returns
        })
        label_report = validate_label_distribution(label_df, verbose=True)

        # 检查标签分布是否合理
        if not label_report['is_balanced']:
            logger.warning(f"⚠️ [{pair}] {label_report['warning'][0]}")
    else:
        logger.info(f"ℹ️ [{pair}] 标签分布验证已禁用")

    # 8. 生成JSONL记录并放入队列
    write_start = time.time()
    logger.info(f"[{pair}] 写入JSONL到队列")

    records_generated = 0
    batch = []
    batch_size = config['performance']['batch_size']

    # 统计标签分布
    direction_counts = {-1: 0, 0: 0, 1: 0}

    for i in tqdm(range(len(feature_matrix)), desc=f"[{pair}] 写入队列", leave=False):
        # 构建完整特征向量（2元数据 + N维特征 = expected_dimensions维）
        # 当前配置：2 + 403(13TF×31) = 405维
        full_features = [
            timestamps[i],  # timestamp (1维)
            float(coin_id), # coin_id (1维)
        ]
        # 添加pySFG特征（403维 = 13个时间框架 × 31维/时间框架）
        full_features.extend(feature_matrix[i].tolist())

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
            # ✅ 添加重试机制，避免静默数据丢失
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    output_queue.put(('data', batch), timeout=30)
                    batch = []
                    break  # 成功，退出重试循环
                except queue.Full:
                    if attempt < max_retries - 1:
                        logger.warning(f"⚠️ [{pair}] 队列已满，重试 {attempt + 1}/{max_retries}")
                        time.sleep(2 ** attempt)  # 指数退避：2s, 4s, 8s
                    else:
                        # 重试失败，记录错误并fail-fast
                        logger.error(f"❌ [{pair}] 队列持续满载，{max_retries}次重试失败，丢弃 {len(batch)} 条记录")
                        logger.error(f"   可能原因：Writer进程阻塞或崩溃，建议中止任务并检查")
                        send_done_signal(output_queue, pair)
                        return {'pair': pair, 'success': False, 'error': 'queue_full_after_retries', 'records': 0, 'elapsed': time.time() - start_time}

    # 放入剩余记录
    if batch:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                output_queue.put(('data', batch), timeout=30)
                break
            except queue.Full:
                if attempt < max_retries - 1:
                    logger.warning(f"⚠️ [{pair}] 队列已满（剩余batch），重试 {attempt + 1}/{max_retries}")
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"❌ [{pair}] 无法写入剩余 {len(batch)} 条记录")
                    send_done_signal(output_queue, pair)
                    return {'pair': pair, 'success': False, 'error': 'queue_full_final_batch', 'records': records_generated - len(batch), 'elapsed': time.time() - start_time}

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
# 队列写入进程
# ==================================================

def writer_process(output_queue: Queue, output_path: str, total_pairs: int):
    """
    专用写入进程：从队列读取记录并写入JSONL（orjson优化 + 实时进度条）

    Args:
        output_queue: 数据队列
        output_path: 输出文件路径
        total_pairs: 总币种数
    """
    # 检查orjson是否可用
    use_orjson = PerformanceOptimizer.check_orjson_available()

    logger.info(f"📝 写入进程启动 (PID={os.getpid()}): 输出到 {output_path}")
    logger.info(f"   使用序列化库: {'orjson (2-3倍加速)' if use_orjson else 'json (标准)'}")

    completed_pairs = 0
    total_records = 0
    last_activity = time.time()
    write_start = time.time()

    # 创建进度条（动态更新）
    pbar = tqdm(total=0, desc="📝 写入JSONL", unit="条", leave=True, ncols=100)

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            while True:
                try:
                    # 移除timeout限制，允许长时间运算（KNN指标可能需要数小时）
                    msg_type, data = output_queue.get(timeout=300)  # 5分钟轮询一次，仅用于日志更新
                    last_activity = time.time()

                    if msg_type == 'data':
                        # 批量写入记录（使用orjson优化）
                        batch_size = len(data)
                        for record in data:
                            line = PerformanceOptimizer.serialize_json(record, use_orjson=use_orjson)
                            f.write(line + '\n')
                            total_records += 1

                        # 更新进度条
                        pbar.update(batch_size)

                        # 计算写入速度
                        elapsed = time.time() - write_start
                        throughput = total_records / elapsed if elapsed > 0 else 0
                        pbar.set_postfix_str(f"速度: {throughput:.0f} 条/秒, 完成: {completed_pairs}/{total_pairs}币种")

                        # 定期刷新文件
                        if total_records % 10000 == 0:
                            f.flush()
                            logger.debug(f"📝 已写入 {total_records:,} 条记录 ({throughput:.0f} 条/秒)")

                    elif msg_type == 'done':
                        # 币种处理完成
                        completed_pairs += 1
                        logger.info(f"✓ 币种 {data} 写入完成 ({completed_pairs}/{total_pairs})")

                        if completed_pairs >= total_pairs:
                            elapsed = time.time() - write_start
                            throughput = total_records / elapsed if elapsed > 0 else 0
                            logger.info(f"✅ 所有币种处理完成，总记录数: {total_records:,}, 平均速度: {throughput:.0f} 条/秒")
                            break

                except queue.Empty:
                    # 无timeout限制，仅记录等待时间（用于监控长时间运算的KNN指标）
                    elapsed = time.time() - last_activity
                    logger.info(f"⏳ 等待数据中... (已等待 {elapsed/60:.1f}分钟，KNN指标计算需要较长时间)")

                    # 每30分钟记录一次进度摘要
                    if int(elapsed) % 1800 == 0 and elapsed > 0:
                        logger.info(f"📊 进度摘要: 已完成 {completed_pairs}/{total_pairs} 币种, 已写入 {total_records:,} 条记录")

            # 最终刷新
            f.flush()

    except Exception as e:
        logger.error(f"❌ 写入进程异常: {e}", exc_info=True)
    finally:
        pbar.close()
        total_elapsed = time.time() - write_start
        final_throughput = total_records / total_elapsed if total_elapsed > 0 else 0
        logger.info(f"📝 写入进程结束，总记录数: {total_records:,}, 总耗时: {total_elapsed:.1f}s, 平均速度: {final_throughput:.0f} 条/秒")


# ==================================================
# 主函数
# ==================================================

def main():
    """主函数"""
    # 加载配置
    config_path = PROJECT_ROOT / 'configs' / 'pysfg_factors.yaml'
    config = load_config(str(config_path))

    # 启动时优化CPU设置（从配置读取）
    cpu_cores = config['performance'].get('cpu_cores', 10)  # 默认10核心
    optimize_for_datagen(cpu_cores=cpu_cores)

    # ✅ 启用macOS最大性能模式（风扇最大化）
    PerformanceOptimizer.enable_max_performance_mode()

    # 调试模式
    if config['debug']['enabled']:
        logger.warning("🐛 调试模式已启用")
        config['pairs'] = config['debug']['debug_pairs']
        config['timeframes'] = config['debug']['debug_timeframes']
        config['data']['max_samples'] = config['debug']['debug_samples']

    # 输出配置信息
    expected_dims = config['output']['validation']['expected_dimensions']
    logger.info("=" * 60)
    logger.info("🚀 pySFG因子库数据生成 - 生产版")
    logger.info("=" * 60)
    logger.info(f"币种: {config['pairs']}")
    logger.info(f"时间框架: {config['timeframes']}")
    logger.info(f"指标数: 10个pySFG指标 ({expected_dims}维特征)")
    logger.info(f"并行进程: {config['performance']['num_processes']}")
    logger.info(f"队列大小: {config['performance']['multiprocess_write']['queue_size']}")
    logger.info(f"批次大小: {config['performance']['batch_size']}")
    logger.info(f"orjson可用: {'✓ 是' if PerformanceOptimizer.check_orjson_available() else '✗ 否'}")
    logger.info(f"输出路径: {config['output']['jsonl_path']}")
    logger.info("=" * 60)

    # 创建输出目录
    output_path = PROJECT_ROOT / config['output']['jsonl_path']
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 创建多进程队列（增加队列大小避免死锁）
    manager = Manager()
    queue_size = config['performance']['multiprocess_write']['queue_size']
    output_queue = manager.Queue(maxsize=queue_size)
    logger.info(f"创建队列，最大容量: {queue_size}")

    # 启动写入进程
    writer_proc = Process(
        target=writer_process,
        args=(output_queue, str(output_path), len(config['pairs']))
    )
    writer_proc.start()
    _child_processes.append(writer_proc)  # ✅ 添加到全局进程列表
    logger.info(f"写入进程已启动 (PID={writer_proc.pid})")

    # 准备币种任务
    tasks = []
    for pair in config['pairs']:
        coin_id = config['coin_ids'][pair]
        tasks.append((pair, coin_id, config, output_queue))

    # 多进程并行处理
    logger.info(f"🔄 开始多进程并行处理 ({len(tasks)} 个币种)")
    start_time = time.time()

    pool = None  # 用于异常处理时清理
    results = []  # 初始化结果列表

    try:
        # 使用异步方式避免死锁
        pool = Pool(processes=config['performance']['num_processes'])

        # 使用starmap_async，让worker可以继续运行
        async_result = pool.starmap_async(process_single_pair, tasks)

        # 等待所有任务完成，但设置超时
        try:
            results = async_result.get(timeout=36000)  # 10小时超时（KNN计算耗时长）
        except TimeoutError:
            logger.error("❌ 处理超时（10小时），可能存在死锁")
            results = []

    except KeyboardInterrupt:
        logger.warning("⚠️ 用户中断（Ctrl+C），正在清理...")
        raise  # 重新抛出让信号处理器捕获

    except Exception as e:
        logger.error(f"❌ 多进程处理异常: {e}", exc_info=True)
        results = []

    finally:
        # 清理Pool资源
        if pool is not None:
            logger.info("🔴 关闭worker进程池...")
            pool.close()
            pool.terminate()
            pool.join()
            logger.info("✅ Worker进程池已清理")

    # 等待写入进程完成（设置超时）
    logger.info("等待写入进程完成...")
    writer_proc.join(timeout=300)  # 5分钟超时

    if writer_proc.is_alive():
        logger.error("❌ 写入进程超时，强制终止")
        writer_proc.terminate()
        writer_proc.join()

    total_elapsed = time.time() - start_time

    # 统计结果
    logger.info("=" * 80)
    logger.info("✅ pySFG数据生成完成")
    logger.info("=" * 80)

    total_records = sum(r.get('records', 0) for r in results if r.get('success', False))
    success_count = sum(1 for r in results if r.get('success', False))
    failed_pairs = [r['pair'] for r in results if not r.get('success', False)]

    logger.info(f"📊 执行统计:")
    logger.info(f"   成功币种: {success_count}/{len(results)}")
    if failed_pairs:
        logger.warning(f"   失败币种: {failed_pairs}")
    logger.info(f"   总记录数: {total_records:,}")
    logger.info(f"   总耗时: {total_elapsed:.1f} 秒 ({total_elapsed/60:.1f} 分钟)")

    if success_count > 0:
        avg_throughput = total_records / total_elapsed
        avg_per_pair = total_records / success_count
        logger.info(f"   平均速度: {avg_throughput:.0f} 样本/秒 ({avg_throughput*60:.0f} 样本/分钟)")
        logger.info(f"   平均每币种: {avg_per_pair:,.0f} 条记录")

    # 显示详细的币种统计
    if results:
        logger.info(f"\n📈 各币种详情:")
        for r in results:
            if r.get('success', False):
                records = r.get('records', 0)
                elapsed = r.get('elapsed', 0)
                throughput = records / elapsed if elapsed > 0 else 0
                direction_counts = r.get('direction_counts', {})
                total_dir = sum(direction_counts.values()) if direction_counts else 0

                if total_dir > 0:
                    up_pct = direction_counts.get(1, 0) / total_dir * 100
                    down_pct = direction_counts.get(-1, 0) / total_dir * 100
                    neutral_pct = direction_counts.get(0, 0) / total_dir * 100
                    logger.info(f"   ✓ {r['pair']}: {records:,}条, {elapsed:.1f}s, {throughput:.0f}样本/秒, 方向分布=[↑{up_pct:.1f}% ={neutral_pct:.1f}% ↓{down_pct:.1f}%]")
                else:
                    logger.info(f"   ✓ {r['pair']}: {records:,}条, {elapsed:.1f}s, {throughput:.0f}样本/秒")
            else:
                error = r.get('error', 'unknown')
                logger.warning(f"   ✗ {r['pair']}: 失败 ({error})")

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

        # ✅ 全局NaN比例检查（可通过配置禁用）
        if config['output']['validation'].get('enabled', True) and config['output']['validation'].get('check_nan_ratio', True):
            logger.info("执行全局NaN比例检查...")
            try:
                import json
                total_values = 0
                nan_count = 0
                sample_size = min(line_count, 1000)  # 采样1000条记录以加速

                with open(output_path, 'r') as f:
                    for i, line in enumerate(f):
                        if i >= sample_size:
                            break
                        record = json.loads(line)
                        features = record['input_features']
                        total_values += len(features)
                        nan_count += sum(1 for x in features if x is None or (isinstance(x, float) and np.isnan(x)))

                if total_values > 0:
                    global_nan_ratio = nan_count / total_values
                    max_allowed = config['output']['validation'].get('max_nan_ratio', 0.01)

                    logger.info(f"全局NaN比例: {global_nan_ratio:.4%} (采样{sample_size}条记录)")

                    if global_nan_ratio > max_allowed:
                        logger.error(f"❌ 全局NaN比例过高: {global_nan_ratio:.4%} > {max_allowed:.4%}")
                    else:
                        logger.info(f"✓ 全局NaN比例正常: {global_nan_ratio:.4%} <= {max_allowed:.4%}")
            except Exception as e:
                logger.warning(f"⚠️ 全局NaN检查失败: {e}")
    else:
        logger.error("❌ 输出文件不存在")

    logger.info("=" * 60)

    # 输出失败的币种
    failed_pairs = [r['pair'] for r in results if not r.get('success', False)]
    if failed_pairs:
        logger.warning(f"⚠️ 失败的币种: {failed_pairs}")


if __name__ == '__main__':
    main()
