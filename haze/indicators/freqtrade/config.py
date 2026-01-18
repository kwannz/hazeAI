"""
📘 Freqtrade因子配置中心

集中管理所有42个技术指标因子的配置信息：
- 时间框架列表（与pySFG一致）
- 因子分类（5大类）
- 默认参数
- 最小K线数要求
- 输出列名映射

Author: HazeTrade Team
Date: 2026-01-18
"""

from typing import Dict, List, Any

# ==================================================
# 时间框架配置（与pySFG完全一致）
# ==================================================

# 12个时间框架，从细到粗
TIMEFRAMES: List[str] = [
    '1m',   # 1分钟
    '3m',   # 3分钟
    '5m',   # 5分钟（主时间框架，用于时间对齐）
    '15m',  # 15分钟
    '30m',  # 30分钟
    '1h',   # 1小时
    '2h',   # 2小时
    '4h',   # 4小时
    '6h',   # 6小时
    '12h',  # 12小时
    '1d',   # 1天
    '3d',   # 3天
]

# 主时间框架（用于时间对齐基准）
BASE_TIMEFRAME: str = '5m'


# ==================================================
# 因子分类（5大类，42个因子）
# ==================================================

FACTOR_CATEGORIES: Dict[str, List[str]] = {
    # 1. 趋势类（10个）
    'trend': [
        'sma',      # Simple Moving Average
        'ema',      # Exponential Moving Average
        'wma',      # Weighted Moving Average
        'dema',     # Double Exponential Moving Average
        'tema',     # Triple Exponential Moving Average
        'kama',     # Kaufman Adaptive Moving Average
        'mama',     # MESA Adaptive Moving Average
        'sar',      # Parabolic SAR
        'adx',      # Average Directional Movement Index
        'adxr',     # ADX Rating
    ],

    # 2. 动量类（10个）
    'momentum': [
        'rsi',      # Relative Strength Index
        'mfi',      # Money Flow Index
        'roc',      # Rate of Change
        'rocp',     # Rate of Change Percentage
        'mom',      # Momentum
        'macd',     # MACD (3个输出：macd, signal, hist)
        'stoch',    # Stochastic (2个输出：slowk, slowd)
        'stochf',   # Stochastic Fast (2个输出：fastk, fastd)
        'cci',      # Commodity Channel Index
        'willr',    # Williams %R
    ],

    # 3. 波动类（8个）
    'volatility': [
        'atr',          # Average True Range
        'natr',         # Normalized ATR
        'trange',       # True Range
        'bbands',       # Bollinger Bands (3个输出：upper, mid, lower)
        'stddev',       # Standard Deviation
        'var',          # Variance
        'avgprice',     # Average Price
        'medprice',     # Median Price
    ],

    # 4. 成交量类（8个）
    'volume': [
        'obv',      # On Balance Volume
        'ad',       # Chaikin A/D Line
        'adosc',    # Chaikin A/D Oscillator
        'cmf',      # Chaikin Money Flow (自定义)
        'vwap',     # Volume Weighted Average Price (自定义)
        'pvol',     # Price × Volume (自定义)
        'vroc',     # Volume Rate of Change (自定义)
        'vstd',     # Volume Standard Deviation (自定义)
    ],

    # 5. 形态识别（6个）
    'pattern': [
        'cdl_hammer',           # 锤子线
        'cdl_engulfing',        # 吞没形态
        'cdl_doji',             # 十字星
        'cdl_morningstar',      # 早晨之星
        'cdl_3whitesoldiers',   # 三个白兵
        'cdl_3blackcrows',      # 三只乌鸦
    ],
}


# ==================================================
# 默认参数（每个因子）
# ==================================================

DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
    # 趋势类
    'sma': {'period': 20},
    'ema': {'period': 20},
    'wma': {'period': 20},
    'dema': {'period': 20},
    'tema': {'period': 20},
    'kama': {'period': 30},
    'mama': {'fastlimit': 0.5, 'slowlimit': 0.05},
    'sar': {'acceleration': 0.02, 'maximum': 0.2},
    'adx': {'period': 14},
    'adxr': {'period': 14},

    # 动量类
    'rsi': {'period': 14},
    'mfi': {'period': 14},
    'roc': {'period': 10},
    'rocp': {'period': 10},
    'mom': {'period': 10},
    'macd': {'fastperiod': 12, 'slowperiod': 26, 'signalperiod': 9},
    'stoch': {'fastk_period': 5, 'slowk_period': 3, 'slowd_period': 3},
    'stochf': {'fastk_period': 5, 'fastd_period': 3},
    'cci': {'period': 14},
    'willr': {'period': 14},

    # 波动类
    'atr': {'period': 14},
    'natr': {'period': 14},
    'trange': {},
    'bbands': {'period': 20, 'nbdevup': 2, 'nbdevdn': 2},
    'stddev': {'period': 5},
    'var': {'period': 5},
    'avgprice': {},
    'medprice': {},

    # 成交量类
    'obv': {},
    'ad': {},
    'adosc': {'fastperiod': 3, 'slowperiod': 10},
    'cmf': {'period': 20},
    'vwap': {},
    'pvol': {'period': 20},
    'vroc': {'period': 10},
    'vstd': {'period': 20},

    # 形态识别
    'cdl_hammer': {},
    'cdl_engulfing': {},
    'cdl_doji': {},
    'cdl_morningstar': {},
    'cdl_3whitesoldiers': {},
    'cdl_3blackcrows': {},
}


# ==================================================
# 最小K线数要求（每个因子）
# ==================================================

MIN_BARS_REQUIRED: Dict[str, int] = {
    # 趋势类
    'sma': 20,
    'ema': 20,
    'wma': 20,
    'dema': 20,
    'tema': 20,
    'kama': 30,
    'mama': 30,
    'sar': 2,
    'adx': 28,      # 2 * period
    'adxr': 28,

    # 动量类
    'rsi': 14,
    'mfi': 14,
    'roc': 10,
    'rocp': 10,
    'mom': 10,
    'macd': 34,     # slowperiod(26) + signalperiod(9) - 1
    'stoch': 5,
    'stochf': 5,
    'cci': 14,
    'willr': 14,

    # 波动类
    'atr': 14,
    'natr': 14,
    'trange': 1,
    'bbands': 20,
    'stddev': 5,
    'var': 5,
    'avgprice': 1,
    'medprice': 1,

    # 成交量类
    'obv': 1,
    'ad': 1,
    'adosc': 10,
    'cmf': 20,
    'vwap': 1,
    'pvol': 20,
    'vroc': 10,
    'vstd': 20,

    # 形态识别
    'cdl_hammer': 1,
    'cdl_engulfing': 2,
    'cdl_doji': 1,
    'cdl_morningstar': 3,
    'cdl_3whitesoldiers': 3,
    'cdl_3blackcrows': 3,
}


# ==================================================
# 输出列名映射（多输出因子）
# ==================================================

# 大多数因子只有1个输出，列名与因子名相同
# 以下是多输出因子的列名映射

OUTPUT_COLUMNS: Dict[str, List[str]] = {
    # 单输出因子（大部分）- 列名与因子名相同
    'sma': ['sma'],
    'ema': ['ema'],
    'wma': ['wma'],
    'dema': ['dema'],
    'tema': ['tema'],
    'kama': ['kama'],
    'sar': ['sar'],
    'adx': ['adx'],
    'adxr': ['adxr'],
    'rsi': ['rsi'],
    'mfi': ['mfi'],
    'roc': ['roc'],
    'rocp': ['rocp'],
    'mom': ['mom'],
    'cci': ['cci'],
    'willr': ['willr'],
    'atr': ['atr'],
    'natr': ['natr'],
    'trange': ['trange'],
    'stddev': ['stddev'],
    'var': ['var'],
    'avgprice': ['avgprice'],
    'medprice': ['medprice'],
    'obv': ['obv'],
    'ad': ['ad'],
    'adosc': ['adosc'],
    'cmf': ['cmf'],
    'vwap': ['vwap'],
    'pvol': ['pvol'],
    'vroc': ['vroc'],
    'vstd': ['vstd'],
    'cdl_hammer': ['cdl_hammer'],
    'cdl_engulfing': ['cdl_engulfing'],
    'cdl_doji': ['cdl_doji'],
    'cdl_morningstar': ['cdl_morningstar'],
    'cdl_3whitesoldiers': ['cdl_3whitesoldiers'],
    'cdl_3blackcrows': ['cdl_3blackcrows'],

    # 多输出因子
    'mama': ['mama', 'fama'],                           # 2个输出
    'macd': ['macd', 'macd_signal', 'macd_hist'],       # 3个输出
    'stoch': ['stoch_slowk', 'stoch_slowd'],            # 2个输出
    'stochf': ['stochf_fastk', 'stochf_fastd'],         # 2个输出
    'bbands': ['bbands_upper', 'bbands_mid', 'bbands_lower'],  # 3个输出
}


# ==================================================
# 因子描述信息（用于文档和日志）
# ==================================================

FACTOR_DESCRIPTIONS: Dict[str, str] = {
    # 趋势类
    'sma': 'Simple Moving Average - 简单移动平均线',
    'ema': 'Exponential Moving Average - 指数移动平均线',
    'wma': 'Weighted Moving Average - 加权移动平均线',
    'dema': 'Double Exponential Moving Average - 双重指数移动平均',
    'tema': 'Triple Exponential Moving Average - 三重指数移动平均',
    'kama': 'Kaufman Adaptive Moving Average - 考夫曼自适应移动平均',
    'mama': 'MESA Adaptive Moving Average - MESA自适应移动平均',
    'sar': 'Parabolic SAR - 抛物线转向指标',
    'adx': 'Average Directional Movement Index - 平均趋向指数',
    'adxr': 'ADX Rating - ADX评级',

    # 动量类
    'rsi': 'Relative Strength Index - 相对强弱指标',
    'mfi': 'Money Flow Index - 资金流量指标',
    'roc': 'Rate of Change - 变动率',
    'rocp': 'Rate of Change Percentage - 变动率百分比',
    'mom': 'Momentum - 动量指标',
    'macd': 'Moving Average Convergence Divergence - 移动平均收敛散度',
    'stoch': 'Stochastic Oscillator - 随机振荡器',
    'stochf': 'Stochastic Fast - 快速随机振荡器',
    'cci': 'Commodity Channel Index - 商品通道指数',
    'willr': "Williams %R - 威廉指标",

    # 波动类
    'atr': 'Average True Range - 平均真实波幅',
    'natr': 'Normalized Average True Range - 归一化平均真实波幅',
    'trange': 'True Range - 真实波幅',
    'bbands': 'Bollinger Bands - 布林带',
    'stddev': 'Standard Deviation - 标准差',
    'var': 'Variance - 方差',
    'avgprice': 'Average Price - 平均价格',
    'medprice': 'Median Price - 中位数价格',

    # 成交量类
    'obv': 'On Balance Volume - 能量潮',
    'ad': 'Chaikin A/D Line - 累积派发线',
    'adosc': 'Chaikin A/D Oscillator - 累积派发振荡器',
    'cmf': 'Chaikin Money Flow - 蔡金资金流',
    'vwap': 'Volume Weighted Average Price - 成交量加权平均价',
    'pvol': 'Price × Volume - 价量乘积',
    'vroc': 'Volume Rate of Change - 成交量变动率',
    'vstd': 'Volume Standard Deviation - 成交量标准差',

    # 形态识别
    'cdl_hammer': 'Hammer Pattern - 锤子线形态',
    'cdl_engulfing': 'Engulfing Pattern - 吞没形态',
    'cdl_doji': 'Doji Pattern - 十字星形态',
    'cdl_morningstar': 'Morning Star Pattern - 早晨之星形态',
    'cdl_3whitesoldiers': 'Three White Soldiers - 三个白兵形态',
    'cdl_3blackcrows': 'Three Black Crows - 三只乌鸦形态',
}


# ==================================================
# 维度统计
# ==================================================

# 每个时间框架的总输出维度
DIMENSIONS_PER_TIMEFRAME = {
    'trend': 11,        # 趋势类：9个单输出 + 1个双输出(mama) = 11维
    'momentum': 14,     # 动量类：6个单输出 + 1个三输出(macd) + 2个双输出(stoch) = 14维
    'volatility': 10,   # 波动类：7个单输出 + 1个三输出(bbands) = 10维
    'volume': 8,        # 成交量类：8个单输出 = 8维
    'pattern': 6,       # 形态类：6个单输出 = 6维
    'total': 49,        # 总计：49维/时间框架
}

# 12个时间框架的总维度
TOTAL_FACTOR_DIMENSIONS = DIMENSIONS_PER_TIMEFRAME['total'] * len(TIMEFRAMES)  # 49 × 12 = 588维

# 加上元数据（timestamp + coin_id）
TOTAL_FEATURE_DIMENSIONS = TOTAL_FACTOR_DIMENSIONS + 2  # 588 + 2 = 590维


# ==================================================
# 辅助函数
# ==================================================

def get_all_factors() -> List[str]:
    """
    获取所有42个因子名称列表

    Returns:
        List[str]: 因子名称列表
    """
    all_factors = []
    for category_factors in FACTOR_CATEGORIES.values():
        all_factors.extend(category_factors)
    return all_factors


def get_factors_by_category(category: str) -> List[str]:
    """
    获取指定类别的因子列表

    Args:
        category: 类别名称 ('trend', 'momentum', 'volatility', 'volume', 'pattern')

    Returns:
        List[str]: 因子名称列表

    Raises:
        KeyError: 如果类别不存在
    """
    if category not in FACTOR_CATEGORIES:
        raise KeyError(
            f"未知的因子类别: {category}。"
            f"可用类别: {list(FACTOR_CATEGORIES.keys())}"
        )
    return FACTOR_CATEGORIES[category]


def get_output_dimension(factor_name: str) -> int:
    """
    获取因子的输出维度数

    Args:
        factor_name: 因子名称

    Returns:
        int: 输出维度数（1, 2, 或 3）
    """
    if factor_name not in OUTPUT_COLUMNS:
        raise KeyError(f"未知的因子: {factor_name}")
    return len(OUTPUT_COLUMNS[factor_name])


def validate_factor_config() -> bool:
    """
    验证配置一致性

    检查：
    1. 所有因子都有默认参数
    2. 所有因子都有最小K线数
    3. 所有因子都有输出列名
    4. 所有因子都有描述信息

    Returns:
        bool: 验证通过返回True

    Raises:
        AssertionError: 验证失败时抛出异常
    """
    all_factors = get_all_factors()

    # 检查默认参数
    assert set(all_factors) == set(DEFAULT_PARAMS.keys()), \
        "DEFAULT_PARAMS 缺少部分因子配置"

    # 检查最小K线数
    assert set(all_factors) == set(MIN_BARS_REQUIRED.keys()), \
        "MIN_BARS_REQUIRED 缺少部分因子配置"

    # 检查输出列名
    assert set(all_factors) == set(OUTPUT_COLUMNS.keys()), \
        "OUTPUT_COLUMNS 缺少部分因子配置"

    # 检查描述信息
    assert set(all_factors) == set(FACTOR_DESCRIPTIONS.keys()), \
        "FACTOR_DESCRIPTIONS 缺少部分因子配置"

    return True


# 模块加载时自动验证配置
if __name__ != "__main__":
    # 生产环境：静默验证
    try:
        validate_factor_config()
    except AssertionError as e:
        import warnings
        warnings.warn(f"因子配置验证失败: {e}")


# ==================================================
# 模块测试
# ==================================================

if __name__ == "__main__":
    # 验证配置
    print("=" * 60)
    print("Freqtrade因子配置验证")
    print("=" * 60)

    # 1. 验证配置一致性
    print("\n1. 验证配置一致性...")
    validate_factor_config()
    print("   ✅ 配置一致性验证通过")

    # 2. 统计因子数量
    print("\n2. 因子数量统计:")
    for category, factors in FACTOR_CATEGORIES.items():
        print(f"   {category:12s}: {len(factors):2d}个因子")
    print(f"   {'总计':12s}: {len(get_all_factors()):2d}个因子")

    # 3. 统计维度
    print("\n3. 维度统计:")
    for category, dims in DIMENSIONS_PER_TIMEFRAME.items():
        print(f"   {category:12s}: {dims:2d}维/时间框架")
    print(f"   12时间框架总计: {TOTAL_FACTOR_DIMENSIONS}维")
    print(f"   加元数据总计: {TOTAL_FEATURE_DIMENSIONS}维")

    # 4. 列出多输出因子
    print("\n4. 多输出因子:")
    multi_output = {k: v for k, v in OUTPUT_COLUMNS.items() if len(v) > 1}
    for factor, cols in multi_output.items():
        print(f"   {factor:10s}: {cols}")

    print("\n" + "=" * 60)
    print("配置验证完成！")
    print("=" * 60)
