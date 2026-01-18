"""
Haze Factors 模块

管理技术指标因子的注册和计算

可用注册中心：
- PySFGFactorRegistry: 10个pySFG指标（KNN机器学习 + ICT市场结构）
"""

from haze.factors.pysfg_registry import (
    PySFGFactorRegistry,
    get_registry,
    compute_all_timeframes,
    PYSFG_CATEGORIES,
    DEFAULT_PARAMS,
    MIN_BARS_REQUIRED,
    OUTPUT_COLUMNS,
    INDICATOR_DESCRIPTIONS
)

__all__ = [
    "PySFGFactorRegistry",
    "get_registry",
    "compute_all_timeframes",
    "PYSFG_CATEGORIES",
    "DEFAULT_PARAMS",
    "MIN_BARS_REQUIRED",
    "OUTPUT_COLUMNS",
    "INDICATOR_DESCRIPTIONS"
]
