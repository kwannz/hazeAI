"""
📦 Haze Freqtrade因子库

基于TA-Lib的标准技术指标因子系统，完全独立于pySFG组。

主要模块：
- base: BaseFreqtradeFactor抽象基类
- config: 42个因子的配置信息
- registry: FreqtradeFactorRegistry注册中心
- factors: 42个具体因子实现（5个子模块）

特征空间：
- 42个技术指标
- 12个时间框架
- 590维特征向量（588因子 + 2元数据）

快速开始：
    >>> from haze.indicators.freqtrade import get_registry
    >>> registry = get_registry()
    >>> rsi = registry.get_factor('rsi')
    >>> result = rsi.compute(df)

Author: HazeTrade Team
Date: 2026-01-18
Version: 1.0.0
"""

__version__ = '1.0.0'
__author__ = 'HazeTrade Team'

# 导出核心组件
from .base import BaseFreqtradeFactor, FactorComputeError
from .registry import FreqtradeFactorRegistry, get_registry
from .config import (
    TIMEFRAMES,
    BASE_TIMEFRAME,
    FACTOR_CATEGORIES,
    DEFAULT_PARAMS,
    MIN_BARS_REQUIRED,
    OUTPUT_COLUMNS,
    FACTOR_DESCRIPTIONS,
    TOTAL_FEATURE_DIMENSIONS,
    get_all_factors,
    get_factors_by_category,
)

# 定义公开API
__all__ = [
    # 版本信息
    '__version__',
    '__author__',

    # 核心类
    'BaseFreqtradeFactor',
    'FreqtradeFactorRegistry',
    'FactorComputeError',

    # 便捷函数
    'get_registry',
    'get_all_factors',
    'get_factors_by_category',

    # 配置常量
    'TIMEFRAMES',
    'BASE_TIMEFRAME',
    'FACTOR_CATEGORIES',
    'DEFAULT_PARAMS',
    'MIN_BARS_REQUIRED',
    'OUTPUT_COLUMNS',
    'FACTOR_DESCRIPTIONS',
    'TOTAL_FEATURE_DIMENSIONS',
]
