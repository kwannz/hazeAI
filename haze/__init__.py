"""
Haze - 加密货币量化交易系统

基于 Freqtrade 框架，集成 pySFG 指标库和 m4promax 机器学习模型栈
"""

__version__ = "0.1.0"
__author__ = "Haze Team"

# 导出主要模块
try:
    from haze.indicators.adapter import IndicatorAdapter
except ImportError:
    IndicatorAdapter = None

__all__ = [
    "IndicatorAdapter",
]
