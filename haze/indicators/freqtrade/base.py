"""
📘 Freqtrade因子抽象基类

定义所有freqtrade技术指标因子的统一接口，与pySFG的BaseIndicator保持一致。

主要功能：
1. 标准化因子接口（compute, validate_data）
2. 自动计算最小K线数要求
3. 参数管理和验证
4. OHLCV数据验证

Author: HazeTrade Team
Date: 2026-01-18
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class BaseFreqtradeFactor(ABC):
    """
    Freqtrade因子抽象基类

    所有42个技术指标因子必须继承此基类并实现compute()和_calculate_min_bars()方法。

    设计模式：
    - 与pySFG的BaseIndicator保持接口一致
    - 支持参数化配置
    - 自动验证OHLCV数据完整性
    - 提供统一的错误处理

    使用示例：
        >>> class SMA(BaseFreqtradeFactor):
        ...     def _calculate_min_bars(self):
        ...         return self.params.get('period', 20)
        ...
        ...     def compute(self, df):
        ...         self.validate_data(df)
        ...         period = self.params.get('period', 20)
        ...         df['sma'] = talib.SMA(df['close'].values, timeperiod=period)
        ...         return df
        ...
        >>> sma_indicator = SMA(params={'period': 20})
        >>> result_df = sma_indicator.compute(ohlcv_df)
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        初始化因子实例

        Args:
            params: 因子参数字典，例如 {'period': 20, 'factor': 1.5}
                   如果为None，将使用各因子的默认参数
        """
        self.params = params or {}
        self.name = self.__class__.__name__
        self._min_bars = self._calculate_min_bars()

        logger.debug(f"初始化因子 {self.name}，参数: {self.params}, 最小K线数: {self._min_bars}")

    @abstractmethod
    def _calculate_min_bars(self) -> int:
        """
        计算因子所需的最小K线数

        子类必须实现此方法，根据因子参数计算最小K线数。
        例如：SMA(20)需要20根K线，MACD(12,26,9)需要34根K线。

        Returns:
            int: 最小K线数

        示例：
            # SMA因子
            def _calculate_min_bars(self):
                return self.params.get('period', 20)

            # MACD因子
            def _calculate_min_bars(self):
                slow = self.params.get('slow', 26)
                signal = self.params.get('signal', 9)
                return slow + signal - 1
        """
        pass

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算因子值

        子类必须实现此方法，执行实际的因子计算逻辑。
        方法应该：
        1. 调用 self.validate_data(df) 验证输入数据
        2. 计算因子值
        3. 将因子列添加到DataFrame
        4. 返回修改后的DataFrame

        Args:
            df: 包含OHLCV数据的DataFrame，必须包含以下列：
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - （可选）timestamp: UTC时间戳

        Returns:
            pd.DataFrame: 原始df + 新增的因子列

        Raises:
            ValueError: 如果输入数据不符合要求

        注意：
            - 因子列命名规范：小写字母+下划线，例如 'sma', 'macd_hist'
            - 多输出因子应使用后缀区分，例如 'mama', 'fama'
            - NaN值处理：保留NaN，由后续流程统一处理
        """
        pass

    @property
    def min_bars_required(self) -> int:
        """
        返回因子所需的最小K线数

        Returns:
            int: 最小K线数
        """
        return self._min_bars

    def validate_data(self, df: pd.DataFrame) -> None:
        """
        验证输入DataFrame的数据完整性

        检查项：
        1. 必须包含OHLCV五列
        2. K线数量不少于最小要求
        3. 数值列不能全为NaN

        Args:
            df: 输入的OHLCV DataFrame

        Raises:
            ValueError: 数据验证失败时抛出异常

        示例：
            >>> self.validate_data(df)  # 在compute()方法开头调用
        """
        # 检查必需列
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            raise ValueError(
                f"{self.name} 验证失败: 缺少必需列 {missing_cols}。"
                f"输入DataFrame必须包含: {required_cols}"
            )

        # 检查K线数量
        if len(df) < self._min_bars:
            raise ValueError(
                f"{self.name} 验证失败: 需要至少 {self._min_bars} 根K线，"
                f"但只有 {len(df)} 根。"
            )

        # 检查数值列是否全为NaN
        for col in required_cols:
            if df[col].isna().all():
                logger.warning(
                    f"{self.name} 数据质量警告: 列 '{col}' 全部为NaN"
                )

    def __repr__(self) -> str:
        """
        返回因子的字符串表示

        Returns:
            str: 格式化的因子信息
        """
        return (
            f"{self.name}("
            f"params={self.params}, "
            f"min_bars={self._min_bars})"
        )


class FactorComputeError(Exception):
    """
    因子计算异常

    当因子计算过程中发生错误时抛出此异常。
    """
    pass
