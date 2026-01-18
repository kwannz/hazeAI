"""
📘 pySFG 指标适配器
将 pySFG 指标集成到 Freqtrade 策略中

主要功能：
1. 数据格式转换（Freqtrade ↔ pySFG）
2. 指标计算调度
3. 结果合并与索引对齐
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


class IndicatorAdapter:
    """
    pySFG 和 Freqtrade 之间的适配器

    用法示例：
        adapter = IndicatorAdapter()
        df_result = adapter.compute_indicator(
            df=dataframe,
            indicator_class=AISuperTrend,
            indicator_params={'atr_period': 20},
            prefix='ai_st'
        )
    """

    @staticmethod
    def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """
        准备 DataFrame 用于 pySFG 指标计算

        Freqtrade DataFrame 格式：
            - 索引：整数索引
            - 必需列：date, open, high, low, close, volume

        pySFG 要求：
            - 标准 OHLCV 列名（open, high, low, close, volume）
            - 可选：date 列（用于时间序列分析）

        参数：
            df: Freqtrade DataFrame

        返回：
            准备好的 DataFrame（浅拷贝，不修改原始数据）
        """
        # 验证必需列
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            raise ValueError(f"DataFrame 缺少必需列: {missing_columns}")

        # pySFG 期望的是标准列名，Freqtrade 已经符合，无需转换
        # 只需确保数据类型正确，并补齐 timestamp 列（pySFG 多数指标要求）
        df_prepared = df.copy()

        # 补齐 timestamp 列
        if "timestamp" not in df_prepared.columns:
            if "date" in df_prepared.columns:
                df_prepared["timestamp"] = pd.to_datetime(df_prepared["date"], utc=True)
            elif isinstance(df_prepared.index, pd.DatetimeIndex):
                df_prepared["timestamp"] = pd.to_datetime(df_prepared.index, utc=True)
            else:
                raise ValueError("DataFrame 缺少 'timestamp' 列，且无法从 'date' 列或索引推断。")

        # 确保数值列是 float64
        for col in required_columns:
            if col in df_prepared.columns:
                df_prepared[col] = df_prepared[col].astype(np.float64)

        return df_prepared

    @staticmethod
    def merge_indicators(
        df_original: pd.DataFrame,
        df_indicators: pd.DataFrame,
        prefix: str = '',
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        将指标结果合并回原始 DataFrame

        参数：
            df_original: 原始 Freqtrade DataFrame
            df_indicators: pySFG 指标计算结果
            prefix: 列名前缀（例如 'ai_st_'）
            columns: 要合并的列名列表（None=合并所有新列）

        返回：
            合并后的 DataFrame
        """
        # 找出新增的列（排除原始 OHLCV 列）
        original_cols = set(df_original.columns)
        new_cols = [col for col in df_indicators.columns if col not in original_cols]

        # 如果指定了列，则过滤
        if columns is not None:
            new_cols = [col for col in new_cols if col in columns]

        if not new_cols:
            logger.warning("没有新列需要合并")
            return df_original

        # 添加前缀
        rename_dict = {}
        if prefix:
            rename_dict = {col: f"{prefix}_{col}" for col in new_cols}
            df_indicators_renamed = df_indicators[new_cols].rename(columns=rename_dict)
        else:
            df_indicators_renamed = df_indicators[new_cols]

        # 确保索引对齐（修复潜在的索引不匹配问题）
        df_indicators_renamed.index = df_original.index

        # 合并（按索引对齐）
        df_merged = pd.concat([df_original, df_indicators_renamed], axis=1)

        # 填充 NaN（前期数据不足时）
        # pySFG 指标通常会在前 N 行返回 NaN，这是正常的
        # Freqtrade 会自动处理这些 NaN

        return df_merged

    @staticmethod
    def compute_indicator(
        df: pd.DataFrame,
        indicator_instance: Any,
        prefix: str = '',
        columns: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        计算单个 pySFG 指标并合并结果

        参数：
            df: Freqtrade DataFrame
            indicator_instance: pySFG 指标实例（已初始化）
            prefix: 列名前缀
            columns: 要合并的列名列表
            context: 传递给指标的上下文信息

        返回：
            合并指标后的 DataFrame

        示例：
            from pySFG.sfg_auto_trading.indicators import AISuperTrend

            ai_st = AISuperTrend(params={'atr_period': 20})
            df_result = adapter.compute_indicator(
                df=dataframe,
                indicator_instance=ai_st,
                prefix='ai_st'
            )
        """
        # 准备数据
        df_prepared = IndicatorAdapter.prepare_dataframe(df)

        # 检查数据量是否足够
        min_bars = getattr(indicator_instance, '_min_bars', 0)
        if len(df_prepared) < min_bars:
            logger.warning(
                f"{indicator_instance.name} 需要至少 {min_bars} 根K线，"
                f"当前只有 {len(df_prepared)} 根。指标可能无法正确计算。"
            )

        # 计算指标
        try:
            df_with_indicators = indicator_instance.compute(df_prepared, context=context)
        except Exception as e:
            logger.error(f"计算 {indicator_instance.name} 时出错: {e}")
            raise

        # 合并结果
        df_merged = IndicatorAdapter.merge_indicators(
            df_original=df,
            df_indicators=df_with_indicators,
            prefix=prefix,
            columns=columns
        )

        return df_merged

    @staticmethod
    def compute_multiple_indicators(
        df: pd.DataFrame,
        indicators: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        批量计算多个指标

        参数：
            df: Freqtrade DataFrame
            indicators: 指标配置列表
                [
                    {
                        'instance': AISuperTrend(params=...),
                        'prefix': 'ai_st',
                        'columns': ['direction', 'value']  # 可选
                    },
                    ...
                ]

        返回：
            合并所有指标后的 DataFrame
        """
        df_result = df.copy()

        for idx, indicator_config in enumerate(indicators):
            instance = indicator_config.get('instance')
            if instance is None:
                logger.error(f"指标配置 #{idx} 缺少 'instance'")
                continue

            prefix = indicator_config.get('prefix', '')
            columns = indicator_config.get('columns', None)
            context = indicator_config.get('context', None)

            try:
                df_result = IndicatorAdapter.compute_indicator(
                    df=df_result,
                    indicator_instance=instance,
                    prefix=prefix,
                    columns=columns,
                    context=context
                )
                logger.debug(f"成功计算指标: {instance.name} (前缀: {prefix})")
            except Exception as e:
                logger.error(f"计算指标 {instance.name} 失败: {e}")
                # 继续处理其他指标
                continue

        return df_result

    @staticmethod
    def handle_nan_values(df: pd.DataFrame, strategy: str = 'forward_fill') -> pd.DataFrame:
        """
        处理指标计算产生的 NaN 值

        参数：
            df: DataFrame
            strategy: 处理策略
                - 'forward_fill': 向前填充
                - 'backward_fill': 向后填充
                - 'zero': 填充为 0
                - 'drop': 删除包含 NaN 的行（谨慎使用）

        返回：
            处理后的 DataFrame
        """
        if strategy == 'forward_fill':
            return df.fillna(method='ffill')
        elif strategy == 'backward_fill':
            return df.fillna(method='bfill')
        elif strategy == 'zero':
            return df.fillna(0)
        elif strategy == 'drop':
            original_len = len(df)
            df_clean = df.dropna()
            dropped = original_len - len(df_clean)
            if dropped > 0:
                logger.warning(f"删除了 {dropped} 行包含 NaN 的数据")
            return df_clean
        else:
            raise ValueError(f"未知的 NaN 处理策略: {strategy}")
