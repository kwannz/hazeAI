"""
📊 成交量类因子实现

包含8个成交量技术指标（4个TA-Lib原生 + 4个自定义）：
1. OBV - On Balance Volume (能量潮)
2. AD - Chaikin A/D Line (累积/派发线)
3. ADOSC - Chaikin A/D Oscillator (累积/派发振荡器)
4. CMF - Chaikin Money Flow (柴金资金流量)
5. VWAP - Volume Weighted Average Price (成交量加权平均价)
6. PVOL - Price × Volume (价格成交量)
7. VROC - Volume Rate of Change (成交量变动率)
8. VSTD - Volume Standard Deviation (成交量标准差)

总输出维度：8维（8个单输出）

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
# 1. OBV - On Balance Volume
# ==================================================

class OBV(BaseFreqtradeFactor):
    """
    能量潮

    通过累积成交量变化来衡量买卖压力。
    - 价格上涨时累加成交量
    - 价格下跌时累减成交量
    - OBV上升趋势：买盘强劲
    - OBV下降趋势：卖盘强劲

    参数:
        无

    输出:
        obv: 能量潮累积值

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['obv'] = talib.OBV(
            df['close'].values,
            df['volume'].values
        )

        return df


# ==================================================
# 2. AD - Chaikin A/D Line
# ==================================================

class AD(BaseFreqtradeFactor):
    """
    累积/派发线

    基于价格在当日高低价区间中的位置，累积资金流向。
    - 收盘价越接近最高价，资金流入越多（累积）
    - 收盘价越接近最低价，资金流出越多（派发）

    参数:
        无

    输出:
        ad: 累积/派发线

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['ad'] = talib.AD(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            df['volume'].values
        )

        return df


# ==================================================
# 3. ADOSC - Chaikin A/D Oscillator
# ==================================================

class ADOSC(BaseFreqtradeFactor):
    """
    累积/派发振荡器

    A/D线的快慢EMA差值，用于识别动量变化。
    - ADOSC > 0：买盘动量强
    - ADOSC < 0：卖盘动量强
    - ADOSC由负转正：看涨信号
    - ADOSC由正转负：看跌信号

    参数:
        fastperiod: 快速周期，默认3
        slowperiod: 慢速周期，默认10

    输出:
        adosc: 累积/派发振荡器

    最小K线数: slowperiod
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('slowperiod', 10)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        fastperiod = self.params.get('fastperiod', 3)
        slowperiod = self.params.get('slowperiod', 10)

        df['adosc'] = talib.ADOSC(
            df['high'].values,
            df['low'].values,
            df['close'].values,
            df['volume'].values,
            fastperiod=fastperiod,
            slowperiod=slowperiod
        )

        return df


# ==================================================
# 4. CMF - Chaikin Money Flow (自定义)
# ==================================================

class CMF(BaseFreqtradeFactor):
    """
    柴金资金流量

    衡量特定周期内资金流入流出的强度。
    计算逻辑：
    1. Money Flow Multiplier = ((Close - Low) - (High - Close)) / (High - Low)
    2. Money Flow Volume = Multiplier × Volume
    3. CMF = Sum(MF Volume, period) / Sum(Volume, period)

    - CMF > 0：资金流入，买盘强
    - CMF < 0：资金流出，卖盘强
    - CMF接近±1：极端买入/卖出压力

    参数:
        period: 周期，默认20

    输出:
        cmf: 柴金资金流量 (-1 到 1)

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)

        # 计算Money Flow Multiplier
        # 处理high == low的情况（避免除零）
        hl_diff = df['high'] - df['low']
        hl_diff = hl_diff.replace(0, np.nan)  # 将0替换为NaN

        mf_multiplier = (
            ((df['close'] - df['low']) - (df['high'] - df['close']))
            / hl_diff
        )
        mf_multiplier = mf_multiplier.fillna(0)  # NaN填充为0

        # 计算Money Flow Volume
        mf_volume = mf_multiplier * df['volume']

        # 计算CMF
        mf_volume_sum = mf_volume.rolling(period).sum()
        volume_sum = df['volume'].rolling(period).sum()

        # 避免除零
        volume_sum = volume_sum.replace(0, np.nan)
        cmf = mf_volume_sum / volume_sum
        df['cmf'] = cmf.fillna(0)

        return df


# ==================================================
# 5. VWAP - Volume Weighted Average Price (自定义)
# ==================================================

class VWAP(BaseFreqtradeFactor):
    """
    成交量加权平均价

    根据成交量加权的平均价格，常用于机构交易基准。
    计算逻辑：
    1. Typical Price = (High + Low + Close) / 3
    2. VWAP = Cumsum(Typical Price × Volume) / Cumsum(Volume)

    - 价格 > VWAP：多头市场
    - 价格 < VWAP：空头市场
    - VWAP可作为支撑/阻力位

    参数:
        无

    输出:
        vwap: 成交量加权平均价

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        # 计算典型价格
        typical_price = (df['high'] + df['low'] + df['close']) / 3

        # 计算VWAP
        cumulative_tp_volume = (typical_price * df['volume']).cumsum()
        cumulative_volume = df['volume'].cumsum()

        # 避免除零
        cumulative_volume_safe = cumulative_volume.replace(0, np.nan)
        df['vwap'] = (cumulative_tp_volume / cumulative_volume_safe).fillna(typical_price)

        return df


# ==================================================
# 6. PVOL - Price × Volume (自定义)
# ==================================================

class PVOL(BaseFreqtradeFactor):
    """
    价格成交量

    价格与成交量的乘积移动平均，衡量资金活跃度。
    计算逻辑：
    1. PVOL = Mean(Close × Volume, period)

    - PVOL上升：资金活跃度增加
    - PVOL下降：资金活跃度减少
    - 可用于识别大资金进出

    参数:
        period: 周期，默认20

    输出:
        pvol: 价格成交量移动平均

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)

        # 计算价格×成交量的移动平均
        price_volume = df['close'] * df['volume']
        df['pvol'] = price_volume.rolling(period).mean()

        return df


# ==================================================
# 7. VROC - Volume Rate of Change (自定义)
# ==================================================

class VROC(BaseFreqtradeFactor):
    """
    成交量变动率

    成交量相对于N周期前的变化率，衡量成交量变化速度。
    计算逻辑：
    1. VROC = (Volume / Volume[n periods ago] - 1) × 100

    - VROC > 0：成交量增加
    - VROC < 0：成交量减少
    - VROC突然放大：可能出现趋势反转

    参数:
        period: 周期，默认10

    输出:
        vroc: 成交量变动率（百分比形式）

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 10)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 10)

        # 计算成交量变动率
        df['vroc'] = df['volume'].pct_change(periods=period) * 100

        return df


# ==================================================
# 8. VSTD - Volume Standard Deviation (自定义)
# ==================================================

class VSTD(BaseFreqtradeFactor):
    """
    成交量标准差

    成交量在特定周期内的标准差，衡量成交量波动性。
    计算逻辑：
    1. VSTD = Std(Volume, period)

    - VSTD高：成交量波动剧烈，市场活跃
    - VSTD低：成交量稳定，市场平静
    - 可用于识别异常成交量

    参数:
        period: 周期，默认20

    输出:
        vstd: 成交量标准差

    最小K线数: period
    """

    def _calculate_min_bars(self) -> int:
        return self.params.get('period', 20)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        period = self.params.get('period', 20)

        # 计算成交量标准差
        df['vstd'] = df['volume'].rolling(period).std()

        return df


# ==================================================
# 导出所有成交量因子
# ==================================================

__all__ = [
    'OBV',
    'AD',
    'ADOSC',
    'CMF',
    'VWAP',
    'PVOL',
    'VROC',
    'VSTD',
]
