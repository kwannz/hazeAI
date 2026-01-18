"""
Haze 指标模块

包含 pySFG 指标适配器、指标注册表和预设参数
"""

from haze.indicators.adapter import IndicatorAdapter
from haze.indicators.registry import (
    IndicatorRegistry,
    get_registry,
    list_indicators,
    get_indicator,
    get_metadata
)
from haze.indicators.presets import IndicatorPresets

# Registry of available pySFG indicators
# Maps indicator name to module path
AVAILABLE_INDICATORS = {
    "ai_supertrend": "haze.indicators.supertrend",
    "fvg": "haze.indicators.fvg",
    "pd_array": "haze.indicators.pd_array",
}

__all__ = [
    "IndicatorAdapter",
    "IndicatorRegistry",
    "IndicatorPresets",
    "get_registry",
    "list_indicators",
    "get_indicator",
    "get_metadata",
    "AVAILABLE_INDICATORS",
]
