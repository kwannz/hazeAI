"""
📘 Haze 指标注册中心
管理所有 pySFG 指标的注册、查询和实例化

主要功能：
1. 集中管理所有 10 个 pySFG 核心指标
2. 提供统一的指标获取接口
3. 支持参数验证和默认参数管理
4. 指标元数据查询（最小K线数、参数列表等）

符合 Claude Code Agent glue coding 规范
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List, Type
import logging

# 动态添加 pySFG 路径到 sys.path
PYSFG_PATH = Path(__file__).parent.parent.parent / "pySFG"
if PYSFG_PATH.exists() and str(PYSFG_PATH) not in sys.path:
    sys.path.insert(0, str(PYSFG_PATH))
else:
    # 尝试其他可能的路径
    alt_path = Path(__file__).resolve().parent.parent.parent / "pySFG"
    if alt_path.exists() and str(alt_path) not in sys.path:
        sys.path.insert(0, str(alt_path))
        PYSFG_PATH = alt_path

try:
    from sfg_auto_trading.indicators import (
        BaseIndicator,
        AISuperTrend,
        MarketStructureFVG,
        PDArrayBreaker,
        DynamicMACDHA,
        VolumeAlgoProfile,
        AIMomentumIndex,
        LinearRegressionZones,
        PivotSignals,
        ATR2Signals,
        GeneralParameters
    )
except ImportError as e:
    logging.error(f"无法导入 pySFG 指标: {e}")
    raise

logger = logging.getLogger(__name__)


class IndicatorRegistry:
    """
    pySFG 指标注册中心

    用法示例：
        # 获取注册中心实例
        registry = IndicatorRegistry()

        # 查询可用指标
        available = registry.list_indicators()

        # 获取指标实例
        ai_st = registry.get_indicator('ai_supertrend', params={'atr_period': 20})

        # 查询指标元数据
        metadata = registry.get_metadata('ai_supertrend')
        print(f"最小K线数: {metadata['min_bars']}")
    """

    # 指标类映射表 (snake_case → Class)
    _INDICATOR_MAP: Dict[str, Type[BaseIndicator]] = {
        'ai_supertrend': AISuperTrend,
        'market_structure_fvg': MarketStructureFVG,
        'pd_array_breaker': PDArrayBreaker,
        'dynamic_macd_ha': DynamicMACDHA,
        'volume_algo_profile': VolumeAlgoProfile,
        'ai_momentum_index': AIMomentumIndex,
        'linear_regression_zones': LinearRegressionZones,
        'pivot_signals': PivotSignals,
        'atr2_signals': ATR2Signals,
        'general_parameters': GeneralParameters,
    }

    # 指标描述信息
    _INDICATOR_DESCRIPTIONS: Dict[str, str] = {
        'ai_supertrend': 'AI SuperTrend - KNN增强趋势跟踪指标',
        'market_structure_fvg': 'Market Structure FVG - 市场结构 + Fair Value Gap',
        'pd_array_breaker': 'PD Array Breaker - ICT Premium/Discount Arrays + Breaker Blocks',
        'dynamic_macd_ha': 'Dynamic MACD HA - 动态MACD + Heikin Ashi',
        'volume_algo_profile': 'Volume Algo Profile - 成交量分布 (POC/VAH/VAL)',
        'ai_momentum_index': 'AI Momentum Index - 2D KNN动量指数',
        'linear_regression_zones': 'Linear Regression Zones - 线性回归 + 供需区',
        'pivot_signals': 'Pivot Signals - Pivot突破信号',
        'atr2_signals': 'ATR2 Signals - 增强型ATR信号系统',
        'general_parameters': 'General Parameters - 通用参数索引',
    }

    # 指标类别分类（用于策略组合）
    _INDICATOR_CATEGORIES: Dict[str, List[str]] = {
        'trend': ['ai_supertrend', 'dynamic_macd_ha', 'linear_regression_zones'],
        'structure': ['market_structure_fvg', 'pd_array_breaker'],
        'momentum': ['ai_momentum_index', 'atr2_signals'],
        'volume': ['volume_algo_profile'],
        'reversal': ['pivot_signals'],
        'utility': ['general_parameters'],
    }

    def __init__(self):
        """初始化指标注册中心"""
        logger.debug(f"IndicatorRegistry 初始化，注册了 {len(self._INDICATOR_MAP)} 个指标")

    def list_indicators(self, category: Optional[str] = None) -> Dict[str, str]:
        """
        列出所有可用指标

        参数：
            category: 指标类别过滤（trend/structure/momentum/volume/reversal/utility）
                     None 表示返回所有指标

        返回：
            {指标名称: 描述} 的字典

        示例：
            >>> registry.list_indicators()
            {'ai_supertrend': 'AI SuperTrend - KNN增强趋势跟踪指标', ...}

            >>> registry.list_indicators(category='trend')
            {'ai_supertrend': 'AI SuperTrend - KNN增强趋势跟踪指标', ...}
        """
        if category is None:
            return self._INDICATOR_DESCRIPTIONS.copy()

        if category not in self._INDICATOR_CATEGORIES:
            raise ValueError(
                f"未知类别: {category}. "
                f"可用类别: {list(self._INDICATOR_CATEGORIES.keys())}"
            )

        indicator_names = self._INDICATOR_CATEGORIES[category]
        return {
            name: self._INDICATOR_DESCRIPTIONS[name]
            for name in indicator_names
        }

    def get_indicator(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None
    ) -> BaseIndicator:
        """
        获取指标实例

        参数：
            name: 指标名称（snake_case，如 'ai_supertrend'）
            params: 指标参数字典（None 使用默认参数）

        返回：
            初始化后的指标实例

        抛出：
            ValueError: 指标名称不存在

        示例：
            >>> ai_st = registry.get_indicator('ai_supertrend', {'atr_period': 20})
            >>> df_result = ai_st.compute(df)
        """
        if name not in self._INDICATOR_MAP:
            raise ValueError(
                f"未知指标: {name}. "
                f"可用指标: {list(self._INDICATOR_MAP.keys())}"
            )

        indicator_class = self._INDICATOR_MAP[name]

        # 实例化指标
        try:
            indicator_instance = indicator_class(params=params)
            logger.debug(f"成功创建指标实例: {name} (params={params})")
            return indicator_instance
        except Exception as e:
            logger.error(f"创建指标 {name} 失败: {e}")
            raise

    def get_indicator_class(self, name: str) -> Type[BaseIndicator]:
        """
        获取指标类（不实例化）

        参数：
            name: 指标名称

        返回：
            指标类（未实例化）

        示例：
            >>> AISuperTrendClass = registry.get_indicator_class('ai_supertrend')
            >>> instance = AISuperTrendClass(params={...})
        """
        if name not in self._INDICATOR_MAP:
            raise ValueError(
                f"未知指标: {name}. "
                f"可用指标: {list(self._INDICATOR_MAP.keys())}"
            )

        return self._INDICATOR_MAP[name]

    def get_metadata(self, name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        获取指标元数据

        参数：
            name: 指标名称
            params: 参数（用于计算 min_bars，可选）

        返回：
            元数据字典，包含：
                - name: 指标名称
                - class_name: 类名
                - description: 描述
                - min_bars: 最小K线数
                - category: 所属类别

        示例：
            >>> metadata = registry.get_metadata('ai_supertrend')
            >>> print(metadata['min_bars'])
            91
        """
        if name not in self._INDICATOR_MAP:
            raise ValueError(f"未知指标: {name}")

        indicator_class = self._INDICATOR_MAP[name]

        # 创建临时实例以获取 min_bars（需要参数计算）
        temp_instance = indicator_class(params=params)

        # 查找类别
        categories = [
            cat for cat, indicators in self._INDICATOR_CATEGORIES.items()
            if name in indicators
        ]

        return {
            'name': name,
            'class_name': indicator_class.__name__,
            'description': self._INDICATOR_DESCRIPTIONS.get(name, '无描述'),
            'min_bars': temp_instance.min_bars_required,
            'category': categories[0] if categories else 'unknown',
            'params': temp_instance.get_params(),
        }

    def validate_params(
        self,
        name: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        验证并标准化参数

        参数：
            name: 指标名称
            params: 参数字典

        返回：
            验证后的参数字典（含默认值）

        抛出：
            ValueError: 参数验证失败

        示例：
            >>> validated = registry.validate_params('ai_supertrend', {'atr_period': 20})
            >>> print(validated)
            {'atr_period': 20, 'atr_factor': 1.5, ...}
        """
        if name not in self._INDICATOR_MAP:
            raise ValueError(f"未知指标: {name}")

        # 创建实例以获取默认参数
        indicator_class = self._INDICATOR_MAP[name]
        default_instance = indicator_class(params=None)
        default_params = default_instance.get_params()

        # 合并用户参数和默认参数
        validated_params = default_params.copy()
        validated_params.update(params)

        # 基本类型检查
        for key, value in params.items():
            if not isinstance(value, (int, float, str, bool, list, dict, type(None))):
                raise ValueError(
                    f"参数 {key} 的值类型无效: {type(value).__name__}. "
                    f"支持类型: int, float, str, bool, list, dict, None"
                )

        logger.debug(f"参数验证通过: {name}, validated_params={validated_params}")
        return validated_params

    def get_categories(self) -> Dict[str, List[str]]:
        """
        获取指标分类信息

        返回：
            {类别: [指标名称列表]} 的字典

        示例：
            >>> categories = registry.get_categories()
            >>> print(categories['trend'])
            ['ai_supertrend', 'dynamic_macd_ha', 'linear_regression_zones']
        """
        return self._INDICATOR_CATEGORIES.copy()

    def search_indicators(self, keyword: str) -> Dict[str, str]:
        """
        按关键词搜索指标

        参数：
            keyword: 搜索关键词（不区分大小写）

        返回：
            匹配的指标字典

        示例：
            >>> results = registry.search_indicators('trend')
            >>> print(results)
            {'ai_supertrend': 'AI SuperTrend - KNN增强趋势跟踪指标'}
        """
        keyword_lower = keyword.lower()

        results = {}
        for name, description in self._INDICATOR_DESCRIPTIONS.items():
            if (keyword_lower in name.lower() or
                keyword_lower in description.lower()):
                results[name] = description

        return results

    def create_indicator_batch(
        self,
        configs: List[Dict[str, Any]]
    ) -> Dict[str, BaseIndicator]:
        """
        批量创建指标实例

        参数：
            configs: 指标配置列表
                [
                    {'name': 'ai_supertrend', 'params': {'atr_period': 20}},
                    {'name': 'market_structure_fvg', 'params': {...}},
                ]

        返回：
            {指标名称: 实例} 的字典

        示例：
            >>> configs = [
            ...     {'name': 'ai_supertrend', 'params': {'atr_period': 20}},
            ...     {'name': 'market_structure_fvg'},
            ... ]
            >>> instances = registry.create_indicator_batch(configs)
            >>> print(instances.keys())
            dict_keys(['ai_supertrend', 'market_structure_fvg'])
        """
        instances = {}

        for config in configs:
            name = config.get('name')
            if not name:
                logger.warning(f"跳过无效配置（缺少 'name'）: {config}")
                continue

            params = config.get('params', None)

            try:
                instances[name] = self.get_indicator(name, params)
            except Exception as e:
                logger.error(f"创建指标 {name} 失败: {e}")
                # 继续处理其他指标
                continue

        logger.info(f"批量创建完成: {len(instances)}/{len(configs)} 个指标成功")
        return instances


# 全局单例注册中心
_global_registry: Optional[IndicatorRegistry] = None


def get_registry() -> IndicatorRegistry:
    """
    获取全局指标注册中心单例

    返回：
        IndicatorRegistry 实例

    示例：
        >>> from haze.indicators.registry import get_registry
        >>> registry = get_registry()
        >>> ai_st = registry.get_indicator('ai_supertrend')
    """
    global _global_registry

    if _global_registry is None:
        _global_registry = IndicatorRegistry()

    return _global_registry


# 便捷函数（直接调用全局注册中心）
def list_indicators(category: Optional[str] = None) -> Dict[str, str]:
    """便捷函数：列出所有指标"""
    return get_registry().list_indicators(category)


def get_indicator(name: str, params: Optional[Dict[str, Any]] = None) -> BaseIndicator:
    """便捷函数：获取指标实例"""
    return get_registry().get_indicator(name, params)


def get_metadata(name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """便捷函数：获取指标元数据"""
    return get_registry().get_metadata(name, params)


# Claude Agent 接入点：展示所有可用指标
if __name__ == "__main__":
    print("=" * 60)
    print("Haze 指标注册中心 - 可用指标列表")
    print("=" * 60)

    registry = get_registry()

    # 按类别展示
    categories = registry.get_categories()

    for category, indicators in categories.items():
        print(f"\n【{category.upper()}】")
        for indicator_name in indicators:
            description = registry._INDICATOR_DESCRIPTIONS[indicator_name]
            metadata = registry.get_metadata(indicator_name)
            min_bars = metadata['min_bars']
            print(f"  - {indicator_name:30} | {description:50} | min_bars={min_bars}")

    print("\n" + "=" * 60)
    print("使用示例:")
    print("  from haze.indicators.registry import get_indicator")
    print("  ai_st = get_indicator('ai_supertrend', params={'atr_period': 20})")
    print("  df_result = ai_st.compute(df)")
    print("=" * 60)
