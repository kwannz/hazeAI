"""
📘 Freqtrade因子注册中心

管理所有42个技术指标因子的注册、查询和实例化，设计模式仿照pySFG的IndicatorRegistry。

主要功能：
1. 集中管理所有42个freqtrade因子类
2. 提供统一的因子获取接口
3. 支持参数验证和默认参数管理
4. 因子元数据查询（最小K线数、输出列名等）

Author: HazeTrade Team
Date: 2026-01-18
"""

import logging
from typing import Dict, List, Optional, Type, Any

from .base import BaseFreqtradeFactor
from .config import (
    FACTOR_CATEGORIES,
    DEFAULT_PARAMS,
    MIN_BARS_REQUIRED,
    OUTPUT_COLUMNS,
    FACTOR_DESCRIPTIONS,
    get_all_factors,
    get_factors_by_category,
)

logger = logging.getLogger(__name__)


class FreqtradeFactorRegistry:
    """
    Freqtrade因子注册中心

    与pySFG的IndicatorRegistry保持接口一致，便于后续组合使用。

    使用示例：
        >>> registry = FreqtradeFactorRegistry()
        >>>
        >>> # 查询可用因子
        >>> available = registry.list_factors()
        >>> print(f"可用因子: {len(available)}个")
        >>>
        >>> # 获取因子实例（使用默认参数）
        >>> rsi = registry.get_factor('rsi')
        >>> result = rsi.compute(df)
        >>>
        >>> # 获取因子实例（自定义参数）
        >>> sma_50 = registry.get_factor('sma', params={'period': 50})
        >>>
        >>> # 查询因子元数据
        >>> metadata = registry.get_metadata('macd')
        >>> print(f"最小K线数: {metadata['min_bars']}")
        >>> print(f"输出列: {metadata['output_columns']}")
    """

    def __init__(self):
        """
        初始化注册中心

        注意：具体因子类将在Sprint 2实现后导入
        """
        self._factor_map: Dict[str, Type[BaseFreqtradeFactor]] = {}
        self._initialized = False

        logger.debug("FreqtradeFactorRegistry 初始化完成")

    def _lazy_load_factors(self):
        """
        延迟加载因子类（在首次使用时）

        这种设计允许在Sprint 1完成基础架构，Sprint 2再实现具体因子。
        """
        if self._initialized:
            return

        try:
            # 导入趋势类因子（10个）
            from .factors.trend import (
                SMA, EMA, WMA, DEMA, TEMA,
                KAMA, MAMA, SAR, ADX, ADXR
            )

            # 导入动量类因子（10个）
            from .factors.momentum import (
                RSI, MFI, ROC, ROCP, MOM,
                MACD, STOCH, STOCHF, CCI, WILLR
            )

            # 导入波动类因子（8个）
            from .factors.volatility import (
                ATR, NATR, TRANGE, BBANDS,
                STDDEV, VAR, AVGPRICE, MEDPRICE
            )

            # 导入成交量类因子（8个）
            from .factors.volume import (
                OBV, AD, ADOSC, CMF,
                VWAP, PVOL, VROC, VSTD
            )

            # 导入形态识别因子（6个）
            from .factors.pattern import (
                CDL_HAMMER, CDL_ENGULFING, CDL_DOJI,
                CDL_MORNINGSTAR, CDL_3WHITESOLDIERS, CDL_3BLACKCROWS
            )

            # 构建因子映射表（snake_case名称 → 类）
            self._factor_map = {
                # 趋势类（10个）
                'sma': SMA,
                'ema': EMA,
                'wma': WMA,
                'dema': DEMA,
                'tema': TEMA,
                'kama': KAMA,
                'mama': MAMA,
                'sar': SAR,
                'adx': ADX,
                'adxr': ADXR,

                # 动量类（10个）
                'rsi': RSI,
                'mfi': MFI,
                'roc': ROC,
                'rocp': ROCP,
                'mom': MOM,
                'macd': MACD,
                'stoch': STOCH,
                'stochf': STOCHF,
                'cci': CCI,
                'willr': WILLR,

                # 波动类（8个）
                'atr': ATR,
                'natr': NATR,
                'trange': TRANGE,
                'bbands': BBANDS,
                'stddev': STDDEV,
                'var': VAR,
                'avgprice': AVGPRICE,
                'medprice': MEDPRICE,

                # 成交量类（8个）
                'obv': OBV,
                'ad': AD,
                'adosc': ADOSC,
                'cmf': CMF,
                'vwap': VWAP,
                'pvol': PVOL,
                'vroc': VROC,
                'vstd': VSTD,

                # 形态识别（6个）
                'cdl_hammer': CDL_HAMMER,
                'cdl_engulfing': CDL_ENGULFING,
                'cdl_doji': CDL_DOJI,
                'cdl_morningstar': CDL_MORNINGSTAR,
                'cdl_3whitesoldiers': CDL_3WHITESOLDIERS,
                'cdl_3blackcrows': CDL_3BLACKCROWS,
            }

            self._initialized = True
            logger.info(f"成功加载 {len(self._factor_map)} 个因子类")

        except ImportError as e:
            logger.warning(
                f"因子类尚未实现，延迟加载失败: {e}。"
                f"这是正常的（Sprint 1阶段），将在Sprint 2实现具体因子后可用。"
            )
            self._factor_map = {}

    def get_factor(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None
    ) -> BaseFreqtradeFactor:
        """
        获取因子实例

        Args:
            name: 因子名称（snake_case），例如 'sma', 'macd', 'rsi'
            params: 因子参数字典（可选），例如 {'period': 50}
                   如果为None，将使用config.py中的默认参数

        Returns:
            BaseFreqtradeFactor: 因子实例

        Raises:
            ValueError: 如果因子名称不存在

        示例：
            >>> registry = FreqtradeFactorRegistry()
            >>> # 使用默认参数
            >>> rsi_14 = registry.get_factor('rsi')
            >>> # 自定义参数
            >>> sma_50 = registry.get_factor('sma', params={'period': 50})
        """
        # 延迟加载因子类
        if not self._initialized:
            self._lazy_load_factors()

        # 验证因子名称
        if name not in self._factor_map:
            available_factors = list(self._factor_map.keys())
            raise ValueError(
                f"未知的因子: '{name}'。\n"
                f"可用因子 ({len(available_factors)}个): {available_factors[:10]}..."
            )

        # 合并参数：自定义参数覆盖默认参数
        final_params = DEFAULT_PARAMS.get(name, {}).copy()
        if params:
            final_params.update(params)

        # 实例化因子
        factor_class = self._factor_map[name]
        factor = factor_class(params=final_params)

        logger.debug(f"创建因子实例: {name}, 参数: {final_params}")

        return factor

    def list_factors(
        self,
        category: Optional[str] = None
    ) -> Dict[str, str]:
        """
        列出可用因子

        Args:
            category: 因子类别（可选）
                     - None: 返回所有因子
                     - 'trend': 趋势类因子
                     - 'momentum': 动量类因子
                     - 'volatility': 波动类因子
                     - 'volume': 成交量类因子
                     - 'pattern': 形态识别因子

        Returns:
            Dict[str, str]: 因子名称 → 因子描述

        示例：
            >>> registry = FreqtradeFactorRegistry()
            >>> # 列出所有因子
            >>> all_factors = registry.list_factors()
            >>> # 列出趋势类因子
            >>> trend_factors = registry.list_factors(category='trend')
        """
        if category:
            # 返回指定类别的因子
            factor_names = get_factors_by_category(category)
        else:
            # 返回所有因子
            factor_names = get_all_factors()

        # 构建 {因子名称: 描述} 字典
        result = {
            name: FACTOR_DESCRIPTIONS[name]
            for name in factor_names
        }

        return result

    def get_metadata(self, name: str) -> Dict[str, Any]:
        """
        查询因子元数据

        Args:
            name: 因子名称

        Returns:
            Dict[str, Any]: 因子元数据，包含：
                - 'name': 因子名称
                - 'description': 因子描述
                - 'category': 所属类别
                - 'min_bars': 最小K线数要求
                - 'default_params': 默认参数
                - 'output_columns': 输出列名列表
                - 'output_dimension': 输出维度数

        Raises:
            ValueError: 如果因子名称不存在

        示例：
            >>> registry = FreqtradeFactorRegistry()
            >>> meta = registry.get_metadata('macd')
            >>> print(f"MACD最小K线数: {meta['min_bars']}")
            >>> print(f"MACD输出列: {meta['output_columns']}")
        """
        # 验证因子名称
        all_factors = get_all_factors()
        if name not in all_factors:
            raise ValueError(
                f"未知的因子: '{name}'。\n"
                f"可用因子: {all_factors[:10]}..."
            )

        # 查找所属类别
        category = None
        for cat, factors in FACTOR_CATEGORIES.items():
            if name in factors:
                category = cat
                break

        # 构建元数据
        metadata = {
            'name': name,
            'description': FACTOR_DESCRIPTIONS[name],
            'category': category,
            'min_bars': MIN_BARS_REQUIRED[name],
            'default_params': DEFAULT_PARAMS[name],
            'output_columns': OUTPUT_COLUMNS[name],
            'output_dimension': len(OUTPUT_COLUMNS[name]),
        }

        return metadata

    def compute_all_factors(
        self,
        df,
        category: Optional[str] = None
    ):
        """
        批量计算某类或所有因子

        Args:
            df: OHLCV DataFrame
            category: 因子类别（可选）
                     - None: 计算所有42个因子
                     - 'trend': 仅计算趋势类因子
                     - 其他类别类似

        Returns:
            pd.DataFrame: 原始df + 所有因子列

        注意：
            此方法会计算大量因子，适合数据生成流程。
            单次推理建议使用get_factor()单独计算需要的因子。

        示例：
            >>> registry = FreqtradeFactorRegistry()
            >>> # 计算所有趋势类因子
            >>> df_with_trend = registry.compute_all_factors(df, category='trend')
            >>> # 计算所有42个因子
            >>> df_with_all = registry.compute_all_factors(df)
        """
        # 延迟加载因子类
        if not self._initialized:
            self._lazy_load_factors()

        # 获取目标因子列表
        if category:
            factor_names = get_factors_by_category(category)
        else:
            factor_names = get_all_factors()

        # 批量计算因子
        result_df = df.copy()

        for factor_name in factor_names:
            try:
                # 获取因子实例
                factor = self.get_factor(factor_name)

                # 计算因子
                result_df = factor.compute(result_df)

                logger.debug(f"成功计算因子: {factor_name}")

            except Exception as e:
                logger.error(
                    f"计算因子 {factor_name} 失败: {e}，跳过该因子"
                )
                continue

        return result_df

    def __repr__(self) -> str:
        """返回注册中心的字符串表示"""
        if self._initialized:
            loaded_count = len(self._factor_map)
            return f"FreqtradeFactorRegistry(已加载 {loaded_count} 个因子)"
        else:
            total_count = len(get_all_factors())
            return f"FreqtradeFactorRegistry(待加载 {total_count} 个因子)"


# ==================================================
# 全局单例（便于导入使用）
# ==================================================

# 创建全局注册中心实例
_global_registry = None


def get_registry() -> FreqtradeFactorRegistry:
    """
    获取全局注册中心单例

    Returns:
        FreqtradeFactorRegistry: 全局注册中心实例

    示例：
        >>> from haze.indicators.freqtrade.registry import get_registry
        >>> registry = get_registry()
        >>> rsi = registry.get_factor('rsi')
    """
    global _global_registry

    if _global_registry is None:
        _global_registry = FreqtradeFactorRegistry()
        logger.debug("创建全局FreqtradeFactorRegistry单例")

    return _global_registry


# ==================================================
# 模块测试
# ==================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("FreqtradeFactorRegistry 测试")
    print("=" * 60)

    # 1. 创建注册中心
    print("\n1. 创建注册中心...")
    registry = FreqtradeFactorRegistry()
    print(f"   {registry}")

    # 2. 列出所有因子
    print("\n2. 列出所有因子...")
    all_factors = registry.list_factors()
    print(f"   总计: {len(all_factors)} 个因子")

    # 3. 列出各类别因子
    print("\n3. 各类别因子统计:")
    for category in ['trend', 'momentum', 'volatility', 'volume', 'pattern']:
        factors = registry.list_factors(category=category)
        print(f"   {category:12s}: {len(factors):2d} 个因子")

    # 4. 查询因子元数据
    print("\n4. 查询因子元数据:")
    test_factors = ['sma', 'macd', 'bbands', 'rsi']
    for factor_name in test_factors:
        meta = registry.get_metadata(factor_name)
        print(f"   {factor_name:10s}: "
              f"{meta['min_bars']:2d}根K线, "
              f"{meta['output_dimension']}维输出, "
              f"列名={meta['output_columns']}")

    # 5. 尝试获取因子实例（如果因子类已实现）
    print("\n5. 尝试获取因子实例...")
    try:
        sma = registry.get_factor('sma', params={'period': 20})
        print(f"   ✅ 成功创建: {sma}")
    except (ImportError, ValueError) as e:
        print(f"   ⏸️  因子类尚未实现（Sprint 2阶段）: {type(e).__name__}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
