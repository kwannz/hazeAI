"""
📈 动量类因子实现

包含10个基于TA-Lib的动量技术指标：
1. RSI - Relative Strength Index (相对强弱指标)
2. MFI - Money Flow Index (资金流量指标)
3. ROC - Rate of Change (变动率)
4. ROCP - Rate of Change Percentage (变动率百分比)
5. MOM - Momentum (动量)
6. MACD - Moving Average Convergence Divergence (移动平均收敛散度，3个输出)
7. STOCH - Stochastic Oscillator (随机振荡器，2个输出)
8. STOCHF - Stochastic Fast (快速随机振荡器，2个输出)
9. CCI - Commodity Channel Index (商品通道指数)
10. WILLR - Williams %R (威廉指标)

总输出维度：14维（6个单输出 + 1个三输出 + 2个双输出）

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
# 1. RSI - Relative Strength Index
# ==================================================

class RSI(BaseFreqtradeFactor):
    """
    相对强弱指标

    衡量价格上涨动力与下跌动力的相对强度。
    - RSI > 70: 超买区域
    - RSI < 30: 超卖区域
    - RSI = 50: 中性

    参数:
        period: 周期，默认14

    输出:
        rsi: 相对强弱指数 (0-100)

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)
        df['rsi'] = talib.RSI(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 2. MFI - Money Flow Index
# ==================================================

class MFI(BaseFreqtradeFactor):
    """
    资金流量指标

    结合价格和成交量的动量指标，衡量资金流入流出强度。
    - MFI > 80: 超买
    - MFI < 20: 超卖

    参数:
        period: 周期，默认14

    输出:
        mfi: 资金流量指数 (0-100)

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['mfi'] = talib.MFI(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            df['volume'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 3. ROC - Rate of Change
# ==================================================

class ROC(BaseFreqtradeFactor):
    """
    变动率

    衡量当前价格与N周期前价格的变化幅度。
    正值表示上涨，负值表示下跌。

    参数:
        period: 周期，默认10

    输出:
        roc: 变动率（百分比形式）

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 10)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 10)
        df['roc'] = talib.ROC(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 4. ROCP - Rate of Change Percentage
# ==================================================

class ROCP(BaseFreqtradeFactor):
    """
    变动率百分比

    与ROC类似，但输出为小数形式的百分比。
    例如：0.05表示5%的涨幅。

    参数:
        period: 周期，默认10

    输出:
        rocp: 变动率百分比（小数形式）

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 10)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 10)
        df['rocp'] = talib.ROCP(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 5. MOM - Momentum
# ==================================================

class MOM(BaseFreqtradeFactor):
    """
    动量指标

    当前价格与N周期前价格的差值。
    正值表示上升动量，负值表示下降动量。

    参数:
        period: 周期，默认10

    输出:
        mom: 动量值（价格差）

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 10)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 10)
        df['mom'] = talib.MOM(df['close'].values, timeperiod=period)

        return df


# ==================================================
# 6. MACD - Moving Average Convergence Divergence
# ==================================================

class MACD(BaseFreqtradeFactor):
    """
    移动平均收敛散度

    最经典的趋势动量指标之一，由三条线组成：
    - MACD线：快速EMA - 慢速EMA
    - Signal线：MACD的EMA
    - Histogram：MACD - Signal

    交易信号：
    - MACD上穿Signal：买入信号
    - MACD下穿Signal：卖出信号
    - Histogram由负转正：看涨
    - Histogram由正转负：看跌

    参数:
        fastperiod: 快速周期，默认12
        slowperiod: 慢速周期，默认26
        signalperiod: 信号周期，默认9

    输出:
        macd: MACD线
        macd_signal: Signal线
        macd_hist: Histogram柱状图

    最小K线数: slowperiod + signalperiod - 1
    """

    def _calculate_min_bars(self) -> int:
        slow = self.params.get('slowperiod', 26)
        signal = self.params.get('signalperiod', 9)
        return slow + signal - 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        fastperiod = self.params.get('fastperiod', 12)
        slowperiod = self.params.get('slowperiod', 26)
        signalperiod = self.params.get('signalperiod', 9)

        macd, signal, hist = talib.MACD(
            df['close'].values,
            fastperiod=fastperiod,
            slowperiod=slowperiod,
            signalperiod=signalperiod
        )

        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist

        return df


# ==================================================
# 7. STOCH - Stochastic Oscillator
# ==================================================

class STOCH(BaseFreqtradeFactor):
    """
    随机振荡器（慢速）

    衡量当前收盘价在过去N周期高低价区间中的位置。
    输出两条线：%K（快线）和%D（慢线）。

    - %K, %D > 80: 超买
    - %K, %D < 20: 超卖
    - %K上穿%D：买入信号
    - %K下穿%D：卖出信号

    参数:
        fastk_period: 快速K周期，默认5
        slowk_period: 慢速K周期，默认3
        slowd_period: 慢速D周期，默认3

    输出:
        stoch_slowk: 慢速%K
        stoch_slowd: 慢速%D

    最小K线数: fastk_period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('fastk_period', 5)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        fastk_period = self.params.get('fastk_period', 5)
        slowk_period = self.params.get('slowk_period', 3)
        slowd_period = self.params.get('slowd_period', 3)

        slowk, slowd = talib.STOCH(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            fastk_period=fastk_period,
            slowk_period=slowk_period,
            slowk_matype=0,  # SMA
            slowd_period=slowd_period,
            slowd_matype=0   # SMA
        )

        df['stoch_slowk'] = slowk
        df['stoch_slowd'] = slowd

        return df


# ==================================================
# 8. STOCHF - Stochastic Fast
# ==================================================

class STOCHF(BaseFreqtradeFactor):
    """
    快速随机振荡器

    比STOCH更敏感，反应更快速。
    输出两条线：FastK和FastD。

    参数:
        fastk_period: 快速K周期，默认5
        fastd_period: 快速D周期，默认3

    输出:
        stochf_fastk: 快速%K
        stochf_fastd: 快速%D

    最小K线数: fastk_period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('fastk_period', 5)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        fastk_period = self.params.get('fastk_period', 5)
        fastd_period = self.params.get('fastd_period', 3)

        fastk, fastd = talib.STOCHF(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            fastk_period=fastk_period,
            fastd_period=fastd_period,
            fastd_matype=0  # SMA
        )

        df['stochf_fastk'] = fastk
        df['stochf_fastd'] = fastd

        return df


# ==================================================
# 9. CCI - Commodity Channel Index
# ==================================================

class CCI(BaseFreqtradeFactor):
    """
    商品通道指数

    衡量价格偏离其统计平均值的程度。
    - CCI > 100: 超买，价格显著高于平均
    - CCI < -100: 超卖，价格显著低于平均
    - CCI在±100之间：正常波动范围

    参数:
        period: 周期，默认14

    输出:
        cci: 商品通道指数

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['cci'] = talib.CCI(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 10. WILLR - Williams %R
# ==================================================

class WILLR(BaseFreqtradeFactor):
    """
    威廉指标

    衡量当前收盘价在过去N周期高低价区间中的相对位置。
    - WILLR > -20: 超买
    - WILLR < -80: 超卖
    - 注意：WILLR的值域为[-100, 0]，与随机指标[0, 100]相反

    参数:
        period: 周期，默认14

    输出:
        willr: 威廉指标 (-100 到 0)

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 14)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 14)

        df['willr'] = talib.WILLR(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            timeperiod=period
        )

        return df


# ==================================================
# 导出所有动量因子
# ==================================================

__all__ = [
    'RSI',
    'MFI',
    'ROC',
    'ROCP',
    'MOM',
    'MACD',
    'STOCH',
    'STOCHF',
    'CCI',
    'WILLR',
]
