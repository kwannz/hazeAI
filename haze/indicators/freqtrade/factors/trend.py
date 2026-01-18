"""
📊 趋势类因子实现

包含10个基于TA-Lib的趋势技术指标：
1. SMA - Simple Moving Average (简单移动平均)
2. EMA - Exponential Moving Average (指数移动平均)
3. WMA - Weighted Moving Average (加权移动平均)
4. DEMA - Double Exponential Moving Average (双重指数移动平均)
5. TEMA - Triple Exponential Moving Average (三重指数移动平均)
6. KAMA - Kaufman Adaptive Moving Average (考夫曼自适应移动平均)
7. MAMA - MESA Adaptive Moving Average (MESA自适应移动平均，2个输出)
8. SAR - Parabolic SAR (抛物线转向指标)
9. ADX - Average Directional Movement Index (平均趋向指数)
10. ADXR - ADX Rating (ADX评级)

总输出维度：11维（9个单输出 + 1个双输出）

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
# 1. SMA - Simple Moving Average
# ==================================================

class SMA(BaseFreqtradeFactor):
    """
    简单移动平均线

    计算指定周期内的算术平均价格，是最基础的趋势指标。

    参数:
        period: 周期，默认20

    输出:
        sma: 简单移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        df['sma'] = talib.SMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 2. EMA - Exponential Moving Average
# ==================================================

class EMA(BaseFreqtradeFactor):
    """
    指数移动平均线

    对近期价格赋予更高权重，对价格变化更敏感。

    参数:
        period: 周期，默认20

    输出:
        ema: 指数移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        df['ema'] = talib.EMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 3. WMA - Weighted Moving Average
# ==================================================

class WMA(BaseFreqtradeFactor):
    """
    加权移动平均线

    线性加权，最近的数据点权重最大。

    参数:
        period: 周期，默认20

    输出:
        wma: 加权移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        df['wma'] = talib.WMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 4. DEMA - Double Exponential Moving Average
# ==================================================

class DEMA(BaseFreqtradeFactor):
    """
    双重指数移动平均

    通过双重平滑减少滞后，响应更快速。

    参数:
        period: 周期，默认20

    输出:
        dema: 双重指数移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        df['dema'] = talib.DEMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 5. TEMA - Triple Exponential Moving Average
# ==================================================

class TEMA(BaseFreqtradeFactor):
    """
    三重指数移动平均

    通过三重平滑进一步减少滞后，反应最快速。

    参数:
        period: 周期，默认20

    输出:
        tema: 三重指数移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)
        df['tema'] = talib.TEMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 6. KAMA - Kaufman Adaptive Moving Average
# ==================================================

class KAMA(BaseFreqtradeFactor):
    """
    考夫曼自适应移动平均

    根据市场波动性自动调整平滑度，在趋势市场中快速，震荡市场中平稳。

    参数:
        period: 周期，默认30

    输出:
        kama: 自适应移动平均值

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 30)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 30)
        df['kama'] = talib.KAMA(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 7. MAMA - MESA Adaptive Moving Average
# ==================================================

class MAMA(BaseFreqtradeFactor):
    """
    MESA自适应移动平均

    使用希尔伯特变换自适应调整，输出两条线：MAMA和FAMA。
    交叉信号可用于趋势判断。

    参数:
        fastlimit: 快速限制，默认0.5
        slowlimit: 慢速限制，默认0.05

    输出:
        mama: MESA自适应移动平均（快线）
        fama: Following Adaptive Moving Average（慢线）

    最小K线数: 30（经验值）
    """

    def _calculate_min_bars(self) -> int:
        return 30

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        fastlimit = self.params.get('fastlimit', 0.5)
        slowlimit = self.params.get('slowlimit', 0.05)

        mama, fama = talib.MAMA(
            df['close'].values,
            fastlimit=fastlimit,
            slowlimit=slowlimit
        )

        df['mama'] = mama
        df['fama'] = fama

        return df


# ==================================================
# 8. SAR - Parabolic SAR
# ==================================================

class SAR(BaseFreqtradeFactor):
    """
    抛物线转向指标

    通过抛物线跟踪价格，提供止损位和趋势反转信号。
    当价格突破SAR点时，表示趋势可能反转。

    参数:
        acceleration: 加速因子，默认0.02
        maximum: 最大加速因子，默认0.2

    输出:
        sar: 抛物线SAR值

    最小K线数: 2
    """

    def _calculate_min_bars(self) -> int:
        return 2

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        acceleration = self.params.get('acceleration', 0.02)
        maximum = self.params.get('maximum', 0.2)

        df['sar'] = talib.SAR(
            df['high'].values,
            df['low'].values,
            acceleration=acceleration,
            maximum=maximum
        )

        return df


# ==================================================
# 9. ADX - Average Directional Movement Index
# ==================================================

class ADX(BaseFreqtradeFactor):
    """
    平均趋向指数

    衡量趋势强度的指标，不指示方向。
    - ADX > 25: 强趋势
    - ADX < 20: 弱趋势或横盘

    参数:
        period: 周期，默认14

    输出:
        adx: 平均趋向指数

    最小K线数: 2 * period
    """

    def _calculate_min_bars(self) -> int:
        period = self.params.get('period', 14)
        return 2 * period

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['adx'] = talib.ADX(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 10. ADXR - ADX Rating
# ==================================================

class ADXR(BaseFreqtradeFactor):
    """
    ADX评级

    ADX的平滑版本，通过当前ADX与N周期前ADX的平均来计算。
    减少ADX的波动性，提供更稳定的趋势强度信号。

    参数:
        period: 周期，默认14

    输出:
        adxr: ADX评级值

    最小K线数: 2 * period
    """

    def _calculate_min_bars(self) -> int:
        period = self.params.get('period', 14)
        return 2 * period

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['adxr'] = talib.ADXR(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 导出所有趋势因子
# ==================================================

__all__ = [
    'SMA',
    'EMA',
    'WMA',
    'DEMA',
    'TEMA',
    'KAMA',
    'MAMA',
    'SAR',
    'ADX',
    'ADXR',
]
