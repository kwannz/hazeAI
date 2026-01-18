"""
📊 波动类因子实现

包含8个基于TA-Lib的波动性技术指标：
1. ATR - Average True Range (平均真实波幅)
2. NATR - Normalized ATR (归一化平均真实波幅)
3. TRANGE - True Range (真实波幅)
4. BBANDS - Bollinger Bands (布林带，3个输出)
5. STDDEV - Standard Deviation (标准差)
6. VAR - Variance (方差)
7. AVGPRICE - Average Price (平均价格)
8. MEDPRICE - Median Price (中位数价格)

总输出维度：10维（7个单输出 + 1个三输出）

Author: HazeTrade Team
Date: 2026-01-18
"""

import logging
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import talib

from ..base import BaseFreqtradeFactor

logger = logging.getLogger(__name__)


# ==================================================
# 1. ATR - Average True Range
# ==================================================

class ATR(BaseFreqtradeFactor):
    """
    平均真实波幅

    衡量市场波动性的经典指标，值越大波动越剧烈。
    常用于设置止损位（如：2×ATR）。

    参数:
        period: 周期，默认14

    输出:
        atr: 平均真实波幅

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['atr'] = talib.ATR(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 2. NATR - Normalized Average True Range
# ==================================================

class NATR(BaseFreqtradeFactor):
    """
    归一化平均真实波幅

    ATR的归一化版本，表示为价格的百分比。
    便于不同价格水平的资产之间比较波动性。

    参数:
        period: 周期，默认14

    输出:
        natr: 归一化ATR（百分比形式）

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['natr'] = talib.NATR(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 3. TRANGE - True Range
# ==================================================

class TRANGE(BaseFreqtradeFactor):
    """
    真实波幅

    衡量单根K线的波动幅度，考虑跳空缺口。
    True Range = max(high - low, |high - prev_close|, |low - prev_close|)

    参数:
        无

    输出:
        trange: 真实波幅

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['trange'] = talib.TRANGE(
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 4. BBANDS - Bollinger Bands
# ==================================================

class BBANDS(BaseFreqtradeFactor):
    """
    布林带

    经典的波动性指标，由三条线组成：
    - 上轨：中轨 + N×标准差
    - 中轨：简单移动平均
    - 下轨：中轨 - N×标准差

    价格在带内运行表示正常波动，突破带外可能预示反转。

    参数:
        period: 周期，默认20
        nbdevup: 上轨标准差倍数，默认2
        nbdevdn: 下轨标准差倍数，默认2

    输出:
        bbands_upper: 上轨
        bbands_mid: 中轨
        bbands_lower: 下轨

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        nbdevup = self.params.get('nbdevup', 2)
        nbdevdn = self.params.get('nbdevdn', 2)

        upper, mid, lower = talib.BBANDS(
            df['close'].values,
            timeperiod=period,
            nbdevup=nbdevup,
            nbdevdn=nbdevdn,
            matype=0  # SMA
        )

        df['bbands_upper'] = upper
        df['bbands_mid'] = mid
        df['bbands_lower'] = lower

        return df


# ==================================================
# 5. STDDEV - Standard Deviation
# ==================================================

class STDDEV(BaseFreqtradeFactor):
    """
    标准差

    衡量价格偏离平均值的程度，标准差越大波动越大。

    参数:
        period: 周期，默认5

    输出:
        stddev: 标准差

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 5)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 5)

        df['stddev'] = talib.STDDEV(
            df['close'].values,
            timeperiod=period,
            nbdev=1  # 1倍标准差
        )

        return df


# ==================================================
# 6. VAR - Variance
# ==================================================

class VAR(BaseFreqtradeFactor):
    """
    方差

    价格波动的统计度量，方差越大波动越大。
    方差 = 标准差²

    参数:
        period: 周期，默认5

    输出:
        var: 方差

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 5)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 5)

        df['var'] = talib.VAR(
            df['close'].values,
            timeperiod=period,
            nbdev=1
        )

        return df


# ==================================================
# 7. AVGPRICE - Average Price
# ==================================================

class AVGPRICE(BaseFreqtradeFactor):
    """
    平均价格

    单根K线的四价平均：(Open + High + Low + Close) / 4
    提供当前K线的中心价格估计。

    参数:
        无

    输出:
        avgprice: 平均价格

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['avgprice'] = talib.AVGPRICE(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 8. MEDPRICE - Median Price
# ==================================================

class MEDPRICE(BaseFreqtradeFactor):
    """
    中位数价格

    单根K线的高低价中点：(High + Low) / 2
    简单但有效的价格中心估计。

    参数:
        无

    输出:
        medprice: 中位数价格

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['medprice'] = talib.MEDPRICE(
            df['high'].values,
            df['low'].values
        )

        return df


# ==================================================
# 导出所有波动因子
# ==================================================

__all__ = [
    'ATR',
    'NATR',
    'TRANGE',
    'BBANDS',
    'STDDEV',
    'VAR',
    'AVGPRICE',
    'MEDPRICE',
]
