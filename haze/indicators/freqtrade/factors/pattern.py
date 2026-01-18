"""
🕯️ K线形态类因子实现

包含6个基于TA-Lib的K线形态识别指标：
1. CDL_HAMMER - 锤子线（看涨反转信号）
2. CDL_ENGULFING - 吞没形态（反转信号）
3. CDL_DOJI - 十字星（市场犹豫信号）
4. CDL_MORNINGSTAR - 早晨之星（强烈看涨反转）
5. CDL_3WHITESOLDIERS - 三个白兵（持续看涨）
6. CDL_3BLACKCROWS - 三只乌鸦（持续看跌）

总输出维度：6维（6个形态识别输出）

形态返回值说明：
- 100: 看涨形态（或强烈看涨信号）
- 0: 无形态识别
- -100: 看跌形态（或强烈看跌信号）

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
# 1. CDL_HAMMER - 锤子线
# ==================================================

class CDL_HAMMER(BaseFreqtradeFactor):
    """
    锤子线形态识别

    锤子线是一种看涨反转K线形态，特征：
    - 出现在下降趋势末端
    - 实体较小，位于K线上部
    - 下影线长度至少为实体的2倍
    - 上影线很短或没有

    交易信号：
    - 返回100：看涨锤子线，可能预示下跌趋势反转
    - 返回0：无形态
    - 返回-100：倒锤子线（bearish）

    参数:
        无参数

    输出:
        cdl_hammer: 锤子线形态信号 (100/0/-100)

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['cdl_hammer'] = talib.CDLHAMMER(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 2. CDL_ENGULFING - 吞没形态
# ==================================================

class CDL_ENGULFING(BaseFreqtradeFactor):
    """
    吞没形态识别

    吞没形态是强烈的反转信号，由两根K线组成：
    - 看涨吞没：前一根阴线，后一根阳线完全吞没前一根
    - 看跌吞没：前一根阳线，后一根阴线完全吞没前一根

    形态特征：
    - 第二根K线的实体完全包含第一根K线的实体
    - 趋势反转的可靠信号

    交易信号：
    - 返回100：看涨吞没，强烈买入信号
    - 返回0：无形态
    - 返回-100：看跌吞没，强烈卖出信号

    参数:
        无参数

    输出:
        cdl_engulfing: 吞没形态信号 (100/0/-100)

    最小K线数: 2
    """

    def _calculate_min_bars(self) -> int:
        return 2

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['cdl_engulfing'] = talib.CDLENGULFING(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 3. CDL_DOJI - 十字星
# ==================================================

class CDL_DOJI(BaseFreqtradeFactor):
    """
    十字星形态识别

    十字星表示市场犹豫不决，开盘价与收盘价几乎相同。

    形态特征：
    - 实体极小（开盘价≈收盘价）
    - 上下影线可长可短
    - 表示买卖双方力量均衡

    交易含义：
    - 出现在上升趋势：可能预示反转向下
    - 出现在下降趋势：可能预示反转向上
    - 需要结合其他指标确认方向

    交易信号：
    - 返回100：看涨十字星（在下跌趋势中）
    - 返回0：无形态
    - 返回-100：看跌十字星（在上涨趋势中）

    参数:
        无参数

    输出:
        cdl_doji: 十字星形态信号 (100/0/-100)

    最小K线数: 1
    """

    def _calculate_min_bars(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['cdl_doji'] = talib.CDLDOJI(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 4. CDL_MORNINGSTAR - 早晨之星
# ==================================================

class CDL_MORNINGSTAR(BaseFreqtradeFactor):
    """
    早晨之星形态识别

    早晨之星是强烈的看涨反转形态，由三根K线组成：
    1. 第一根：长阴线（下跌延续）
    2. 第二根：小实体星线（十字星或小阴阳线），向下跳空
    3. 第三根：长阳线，向上突破第一根K线中部

    形态特征：
    - 出现在下降趋势末端
    - 星线显示市场犹豫
    - 第三根阳线确认反转

    交易信号：
    - 返回100：早晨之星形态，强烈买入信号
    - 返回0：无形态

    参数:
        penetration: 穿透率，第三根K线进入第一根K线实体的比例，默认0.3

    输出:
        cdl_morningstar: 早晨之星形态信号 (100/0)

    最小K线数: 3
    """

    def _calculate_min_bars(self) -> int:
        return 3

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        penetration = self.params.get('penetration', 0.3)

        df['cdl_morningstar'] = talib.CDLMORNINGSTAR(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values,
            penetration=penetration
        )

        return df


# ==================================================
# 5. CDL_3WHITESOLDIERS - 三个白兵
# ==================================================

class CDL_3WHITESOLDIERS(BaseFreqtradeFactor):
    """
    三个白兵形态识别

    三个白兵是强烈的看涨延续形态，由三根连续上涨的阳线组成。

    形态特征：
    - 三根连续的长阳线
    - 每根K线收盘价高于前一根
    - 每根K线开盘价在前一根实体内
    - 影线较短，表示买方主导

    交易含义：
    - 出现在下降趋势末端：强烈反转信号
    - 出现在上升趋势中：延续信号
    - 表示买方力量强劲

    交易信号：
    - 返回100：三个白兵形态，看涨信号
    - 返回0：无形态

    参数:
        无参数

    输出:
        cdl_3whitesoldiers: 三个白兵形态信号 (100/0)

    最小K线数: 3
    """

    def _calculate_min_bars(self) -> int:
        return 3

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['cdl_3whitesoldiers'] = talib.CDL3WHITESOLDIERS(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 6. CDL_3BLACKCROWS - 三只乌鸦
# ==================================================

class CDL_3BLACKCROWS(BaseFreqtradeFactor):
    """
    三只乌鸦形态识别

    三只乌鸦是强烈的看跌延续形态，由三根连续下跌的阴线组成。

    形态特征：
    - 三根连续的长阴线
    - 每根K线收盘价低于前一根
    - 每根K线开盘价在前一根实体内
    - 影线较短，表示卖方主导

    交易含义：
    - 出现在上升趋势顶部：强烈反转信号
    - 出现在下降趋势中：延续信号
    - 表示卖方力量强劲

    交易信号：
    - 返回-100：三只乌鸦形态，看跌信号
    - 返回0：无形态

    参数:
        无参数

    输出:
        cdl_3blackcrows: 三只乌鸦形态信号 (-100/0)

    最小K线数: 3
    """

    def _calculate_min_bars(self) -> int:
        return 3

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_data(df)

        df['cdl_3blackcrows'] = talib.CDL3BLACKCROWS(
            df['open'].values,
            df['high'].values,
            df['low'].values,
            df['close'].values
        )

        return df


# ==================================================
# 导出所有K线形态因子
# ==================================================

__all__ = [
    'CDL_HAMMER',
    'CDL_ENGULFING',
    'CDL_DOJI',
    'CDL_MORNINGSTAR',
    'CDL_3WHITESOLDIERS',
    'CDL_3BLACKCROWS',
]
