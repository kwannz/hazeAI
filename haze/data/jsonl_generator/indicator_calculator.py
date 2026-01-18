"""
JSONL数据生成器 - 指标计算模块

负责异步并发计算pySFG指标并提取特征值
"""

import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from typing import Dict, List, Tuple, Optional
from multiprocessing import cpu_count

import pandas as pd

from haze.indicators.registry import IndicatorRegistry
from .config import INDICATOR_NAMES, INDICATOR_COLUMN_MAP, CATEGORICAL_ENCODING
from .utils import serialize_dataframe, deserialize_dataframe  # ✅ 使用通用工具


logger = logging.getLogger(__name__)


# ========== 模块级函数（用于ProcessPoolExecutor） ==========

def _compute_indicator_worker(
    indicator_name: str,
    df_dict: Dict
) -> Tuple[str, Optional[pd.DataFrame]]:
    """
    进程池工作函数 - 计算单个指标（可序列化）

    Args:
        indicator_name: 指标名称
        df_dict: DataFrame序列化字典 {'columns': [...], 'data': [...], 'index': [...]}

    Returns:
        (indicator_name, result_df) 元组
    """
    try:
        logger.info(f"   🔹 进程池计算指标: {indicator_name}")

        # ✅ 使用通用工具函数反序列化
        df = deserialize_dataframe(df_dict)

        # 创建指标注册表实例（每个进程一次）
        registry = IndicatorRegistry()

        # 确保timestamp列存在
        df_with_timestamp = df.copy()
        if isinstance(df_with_timestamp.index, pd.DatetimeIndex) and 'timestamp' not in df_with_timestamp.columns:
            df_with_timestamp['timestamp'] = df_with_timestamp.index.astype('int64') // 10**9
            logger.debug(f"   → 从DatetimeIndex生成timestamp列")

        # 计算指标
        indicator = registry.get_indicator(indicator_name)
        result = indicator.compute(df_with_timestamp)

        logger.info(f"   ✅ 进程池完成指标: {indicator_name} ({len(result)} 行)")

        # ✅ 使用通用工具函数序列化
        result_dict = serialize_dataframe(result)

        return (indicator_name, result_dict)

    except Exception as e:
        logger.error(f"   ❌ 进程池计算 {indicator_name} 失败: {e}")
        import traceback
        logger.error(f"   详细错误: {traceback.format_exc()}")
        return (indicator_name, None)


class IndicatorCalculator:
    """
    指标计算器

    使用异步并发计算pySFG指标，并从结果中提取正确的特征列
    """

    def __init__(self, max_workers: Optional[int] = None, use_process_pool: bool = True):
        """
        初始化指标计算器

        Args:
            max_workers: 最大并发工作线程/进程数（默认：CPU核心数）
            use_process_pool: 是否使用进程池（默认True，提升CPU密集型性能）
        """
        self.registry = IndicatorRegistry()
        self.max_workers = max_workers or cpu_count()
        self.use_process_pool = use_process_pool

    def compute_single_indicator(
        self,
        indicator_name: str,
        df: pd.DataFrame
    ) -> Tuple[str, Optional[pd.DataFrame]]:
        """
        计算单个指标（同步版本，用于线程池）

        Args:
            indicator_name: 指标名称
            df: OHLCV数据DataFrame

        Returns:
            (indicator_name, result_df) 元组
        """
        try:
            logger.info(f"   🔹 开始计算指标: {indicator_name}")
            
            # ✅ 修复：确保timestamp作为列存在（pySFG指标需要）
            # 如果df使用DatetimeIndex，将其转换为timestamp列
            df_with_timestamp = df.copy()
            if isinstance(df_with_timestamp.index, pd.DatetimeIndex) and 'timestamp' not in df_with_timestamp.columns:
                df_with_timestamp['timestamp'] = df_with_timestamp.index.astype('int64') // 10**9
                logger.debug(f"   → 从DatetimeIndex生成timestamp列")
            
            indicator = self.registry.get_indicator(indicator_name)
            result = indicator.compute(df_with_timestamp)
            logger.info(f"   ✅ 完成指标: {indicator_name} ({len(result)} 行)")
            return (indicator_name, result)
        except Exception as e:
            logger.error(f"   ❌ 计算 {indicator_name} 失败: {e}")
            import traceback
            logger.error(f"   详细错误: {traceback.format_exc()}")
            return (indicator_name, None)

    async def compute_indicators_async(
        self,
        df: pd.DataFrame,
        indicator_names: Optional[List[str]] = None
    ) -> List[Tuple[str, Optional[pd.DataFrame]]]:
        """
        异步并发计算所有指标（支持进程池和线程池）

        Args:
            df: OHLCV数据DataFrame
            indicator_names: 指标名称列表（默认使用配置中的9个指标）

        Returns:
            List of (indicator_name, result_df) tuples
        """
        if indicator_names is None:
            indicator_names = INDICATOR_NAMES

        loop = asyncio.get_event_loop()

        # 选择执行器类型
        executor_class = ProcessPoolExecutor if self.use_process_pool else ThreadPoolExecutor
        executor_name = "ProcessPool" if self.use_process_pool else "ThreadPool"

        logger.info(f"   🚀 使用 {executor_name} 并发计算 {len(indicator_names)} 个指标...")

        # 序列化DataFrame（用于进程池）
        if self.use_process_pool:
            df_dict = {
                'columns': df.columns.tolist(),
                'data': df.values.tolist(),
                'index': df.index.tolist()
            }

        with executor_class(max_workers=min(len(indicator_names), self.max_workers)) as executor:
            tasks = []
            for name in indicator_names:
                if self.use_process_pool:
                    # 进程池：使用模块级函数
                    task = loop.run_in_executor(
                        executor,
                        _compute_indicator_worker,
                        name,
                        df_dict
                    )
                else:
                    # 线程池：使用实例方法
                    task = loop.run_in_executor(
                        executor,
                        self.compute_single_indicator,
                        name,
                        df
                    )
                tasks.append(task)

            # 并发执行所有任务
            raw_results = await asyncio.gather(*tasks)

            # ✅ 使用通用工具函数反序列化结果
            results = []
            for indicator_name, result_data in raw_results:
                if result_data is None:
                    results.append((indicator_name, None))
                elif self.use_process_pool and isinstance(result_data, dict):
                    # 进程池：反序列化DataFrame
                    result_df = deserialize_dataframe(result_data)
                    results.append((indicator_name, result_df))
                else:
                    # 线程池：直接返回DataFrame
                    results.append((indicator_name, result_data))

            return results

    def compute_indicators_sync(
        self,
        df: pd.DataFrame,
        indicator_names: Optional[List[str]] = None
    ) -> List[Tuple[str, Optional[pd.DataFrame]]]:
        """
        同步方式计算所有指标（包装异步方法）

        Args:
            df: OHLCV数据DataFrame
            indicator_names: 指标名称列表

        Returns:
            List of (indicator_name, result_df) tuples
        """
        # 创建新的事件循环
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            results = loop.run_until_complete(
                self.compute_indicators_async(df, indicator_names)
            )
            return results
        finally:
            # ✅ Bug修复：确保事件循环关闭，释放资源
            loop.close()
            logger.debug("   🔄 事件循环已关闭，资源已释放")

    def extract_indicator_value(
        self,
        indicator_name: str,
        ind_result: Optional[pd.DataFrame],
        default_value: float = 0.0
    ) -> Optional[pd.Series]:
        """
        从指标计算结果中提取单个数值列（精确列名版本）

        基于5个agents 100%源码验证，修正2个列名错误：
        - dynamic_macd_ha: macd_hist → macd_ha_close
        - pivot_signals: pivot_topshift → pivot_buy_signal

        Args:
            indicator_name: 指标名称
            ind_result: 指标计算结果 DataFrame
            default_value: 默认值（未使用，保留接口兼容）

        Returns:
            Series: 提取的数值列，失败时返回None
        """
        if ind_result is None or ind_result.empty:
            return None

        # 获取推荐列名
        target_col = INDICATOR_COLUMN_MAP.get(indicator_name)

        if target_col and target_col in ind_result.columns:
            value = ind_result[target_col]

            # 处理布尔值转换为int（pivot_buy_signal）
            if value.dtype == 'bool':
                logger.info(f"  → 转换 {target_col} (bool) 为 int")
                value = value.astype(int)

            # 处理分类特征编码（如果需要）
            if target_col in CATEGORICAL_ENCODING:
                value = value.map(CATEGORICAL_ENCODING[target_col]).fillna(0)

            logger.info(f"✓ 指标 {indicator_name}: 提取列 '{target_col}' (dtype: {value.dtype})")
            return value

        # 回退：记录警告并返回None
        logger.warning(f"⚠️ 指标 {indicator_name} 的推荐列 {target_col} 不存在于结果中")
        logger.debug(f"   可用列: {list(ind_result.columns)}")
        return None

    def compute_imbalance_feature(
        self,
        df: pd.DataFrame,
        clip_range: Tuple[float, float] = (-1, 1)
    ) -> pd.Series:
        """
        计算成交量失衡特征

        Args:
            df: OHLCV数据DataFrame（必须包含'volume'列）
            clip_range: 裁剪范围（默认 [-1, 1]）

        Returns:
            pd.Series: imbalance特征（volume百分比变化，裁剪到指定范围）
        """
        if 'volume' not in df.columns:
            raise ValueError("DataFrame缺少'volume'列")

        volume_ratio = df['volume'].pct_change().fillna(0)
        imbalance = volume_ratio.clip(*clip_range)

        logger.debug(f"计算imbalance特征完成 (范围: {clip_range})")
        return imbalance
