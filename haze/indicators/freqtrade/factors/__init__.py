"""
📦 Freqtrade因子实现包

包含42个技术指标因子的具体实现，分为5个模块：

1. trend.py - 趋势类因子（10个）
   SMA, EMA, WMA, DEMA, TEMA, KAMA, MAMA, SAR, ADX, ADXR

2. momentum.py - 动量类因子（10个）
   RSI, MFI, ROC, ROCP, MOM, MACD, STOCH, STOCHF, CCI, WILLR

3. volatility.py - 波动类因子（8个）
   ATR, NATR, TRANGE, BBANDS, STDDEV, VAR, AVGPRICE, MEDPRICE

4. volume.py - 成交量类因子（8个）
   OBV, AD, ADOSC, CMF, VWAP, PVOL, VROC, VSTD

5. pattern.py - 形态识别因子（6个）
   CDL_HAMMER, CDL_ENGULFING, CDL_DOJI, CDL_MORNINGSTAR,
   CDL_3WHITESOLDIERS, CDL_3BLACKCROWS

注意：
- 所有因子继承自 BaseFreqtradeFactor
- 必须实现 compute() 和 _calculate_min_bars() 方法
- 命名规范：类名使用大写（如SMA），实例命名小写（如sma）

Author: HazeTrade Team
Date: 2026-01-18
"""

__version__ = '1.0.0'

# ==================== 趋势类因子 (10个) ====================
from .trend import (
    SMA,
    EMA,
    WMA,
    DEMA,
    TEMA,
    KAMA,
    MAMA,
    SAR,
    ADX,
    ADXR,
)

# ==================== 动量类因子 (10个) ====================
from .momentum import (
    RSI,
    MFI,
    ROC,
    ROCP,
    MOM,
    MACD,
    STOCH,
    STOCHF,
    CCI,
    WILLR,
)

# ==================== 波动类因子 (8个) ====================
from .volatility import (
    ATR,
    NATR,
    TRANGE,
    BBANDS,
    STDDEV,
    VAR,
    AVGPRICE,
    MEDPRICE,
)

# ==================== 成交量类因子 (8个) ====================
from .volume import (
    OBV,
    AD,
    ADOSC,
    CMF,
    VWAP,
    PVOL,
    VROC,
    VSTD,
)

# ==================== 形态识别因子 (6个) ====================
from .pattern import (
    CDL_HAMMER,
    CDL_ENGULFING,
    CDL_DOJI,
    CDL_MORNINGSTAR,
    CDL_3WHITESOLDIERS,
    CDL_3BLACKCROWS,
)

# ==================== 导出所有42个因子 ====================
__all__ = [
    # 趋势类 (10)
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

    # 动量类 (10)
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

    # 波动类 (8)
    'ATR',
    'NATR',
    'TRANGE',
    'BBANDS',
    'STDDEV',
    'VAR',
    'AVGPRICE',
    'MEDPRICE',

    # 成交量类 (8)
    'OBV',
    'AD',
    'ADOSC',
    'CMF',
    'VWAP',
    'PVOL',
    'VROC',
    'VSTD',

    # 形态识别 (6)
    'CDL_HAMMER',
    'CDL_ENGULFING',
    'CDL_DOJI',
    'CDL_MORNINGSTAR',
    'CDL_3WHITESOLDIERS',
    'CDL_3BLACKCROWS',
]
