"""
📘 pySFG指标注册中心

管理所有10个pySFG技术指标的注册、查询和计算，提供统一的接口用于数据生成。

核心功能：
1. 集中管理10个pySFG指标（KNN机器学习 + ICT市场结构）
2. 提供统一的计算接口（与FreqtradeFactorRegistry保持一致）
3. 支持参数验证和默认参数管理
4. 指标元数据查询（最小K线数、输出列名等）

pySFG指标分类：
- KNN机器学习类（3个）：AI SuperTrend, AI Momentum Index, ATR2 Signals
- ICT市场结构类（2个）：Market Structure FVG, PD Array Breaker
- 传统指标类（5个）：Dynamic MACD HA, Linear Regression Zones, Volume Algo Profile, Pivot Signals, General Parameters

特征维度对比：
- Freqtrade: 42个指标 → 590维特征（2 metadata + 12 TF × 49 dims/TF）
- pySFG: 10个指标 → 374维特征（2 metadata + 12 TF × 31 dims/TF）
- 优势：特征数减少37%，但信息密度更高（KNN + ICT理论）

Author: HazeTrade Team
Date: 2026-01-18
"""

import logging
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

# 添加pySFG路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYSFG_PATH = PROJECT_ROOT / "pySFG"
if str(PYSFG_PATH) not in sys.path:
    sys.path.insert(0, str(PYSFG_PATH))

logger = logging.getLogger(__name__)


# ==================================================
# pySFG指标元数据配置
# ==================================================

# 指标分类
PYSFG_CATEGORIES = {
    'knn_ml': ['ai_supertrend', 'ai_momentum_index', 'atr2_signals'],
    'ict_structure': ['market_structure_fvg', 'pd_array_breaker'],
    'traditional': ['dynamic_macd_ha', 'linear_regression_zones',
                   'volume_algo_profile', 'pivot_signals', 'general_parameters']
}

# 默认参数配置（与Pine Script对齐）
DEFAULT_PARAMS = {
    'ai_supertrend': {
        'knn_k': 8,
        'atr_period': 10,
        'factor': 3.0
    },
    'market_structure_fvg': {
        'swing_length': 5,
        'fvg_auto_threshold': True,
        'fvg_threshold': 0.0
    },
    'ai_momentum_index': {
        'knn_k': 5,
        'knn_mult': 10.0,
        'rsi_period': 14
    },
    'pd_array_breaker': {
        'pd_lookback': 50,
        'breaker_threshold': 0.01
    },
    'atr2_signals': {
        'knn_k': 8,
        'atr_period': 14,
        'mlmi_period': 200
    },
    'dynamic_macd_ha': {
        'fast_period': 12,
        'slow_period': 26,
        'signal_period': 9
    },
    'linear_regression_zones': {
        'lookback': 100,
        'bandwidth': 1.0
    },
    'volume_algo_profile': {
        'poc_period': 20,
        'value_area_pct': 0.7
    },
    'pivot_signals': {
        'pivot_type': 'traditional'
    },
    'general_parameters': {}
}

# 最小K线需求（与INDICATOR_MANAGEMENT.md对齐）
MIN_BARS_REQUIRED = {
    'ai_supertrend': 2000,        # KNN需要大样本
    'market_structure_fvg': 200,  # Swing检测
    'ai_momentum_index': 500,     # KNN + RSI
    'pd_array_breaker': 150,      # PD Array回溯
    'atr2_signals': 500,          # MLMI需要历史数据
    'dynamic_macd_ha': 50,        # MACD计算
    'linear_regression_zones': 150,  # 线性回归
    'volume_algo_profile': 100,   # POC/VAH/VAL
    'pivot_signals': 14,          # 枢轴点
    'general_parameters': 14      # 基础计算
}

# 输出列名（每个指标的输出维度）
OUTPUT_COLUMNS = {
    # ✅ 2026-01-19: 更新为pySFG源代码实际输出的完整列名
    # 完整特征空间：2 + 13×205 = 2,667维（vs 旧配置405维）

    'ai_supertrend': [  # 15列 (KNN趋势预测 + 波段调整 + 信号)
        'ai_st_base_ma', 'ai_st_atr', 'ai_st_upper_band', 'ai_st_lower_band',
        'ai_st_supertrend', 'ai_st_direction', 'ai_st_upper_band_adj',
        'ai_st_lower_band_adj', 'ai_st_knn_prediction', 'ai_st_label',
        'ai_st_start_trend_up', 'ai_st_start_trend_down', 'ai_st_trend_up',
        'ai_st_trend_down', 'ai_st_signal'
    ],

    'market_structure_fvg': [  # 10列 (BOS/CHoCH + FVG检测)
        'ms_swing_high', 'ms_swing_low', 'ms_structure', 'ms_trend',
        'ms_bos', 'ms_choch', 'ms_signal_type', 'ms_fvg_bullish',
        'ms_fvg_bearish', 'ms_active_fvg_count'
    ],

    'ai_momentum_index': [  # 19列 (KNN动量 + 超买超卖 + MA交叉)
        'ai_mom_knn', 'ai_mom_smoothed', 'ai_mom_upper', 'ai_mom_lower',
        'ai_mom_upper_band', 'ai_mom_lower_band', 'ai_mom_overbought',
        'ai_mom_oversold', 'ai_mom_ma', 'ai_mom_buy_signal', 'ai_mom_sell_signal',
        'ai_mom_p_ob_over', 'ai_mom_p_ob_under', 'ai_mom_p_os_over',
        'ai_mom_p_os_under', 'ai_mom_p_mid_over', 'ai_mom_p_mid_under',
        'ai_mom_p_ma_over', 'ai_mom_p_ma_under'
    ],

    'pd_array_breaker': [  # 36列 (Breaker Block + Premium/Discount + 止盈止损)
        'pd_bullish_breaker', 'pd_bearish_breaker', 'pd_premium_top',
        'pd_equilibrium', 'pd_discount_bottom', 'pd_active_breakers',
        'pd_bb_dir', 'pd_bb_top', 'pd_bb_bottom', 'pd_bb_avg',
        'pd_tp1', 'pd_tp2', 'pd_tp3', 'pd_bb_mitigated',
        'pd_bbplus', 'pd_bbmin', 'pd_bb_end_bl', 'pd_bb_end_br',
        'pd_ll1_break', 'pd_ll2_break', 'pd_hh1_break', 'pd_hh2_break',
        'pd_sw1_break_up', 'pd_sw2_break_up', 'pd_sw1_break_dn', 'pd_sw2_break_dn',
        'pd_sign_up', 'pd_sign_dn', 'pd_cancel_up', 'pd_cancel_dn',
        'pd_tp_up1', 'pd_tp_up2', 'pd_tp_up3', 'pd_tp_dn1', 'pd_tp_dn2', 'pd_tp_dn3'
    ],

    'atr2_signals': [  # 22列 (MLMI + RSI + MA交叉 + 趋势确认)
        'atr2_atr', 'atr2_mlmi', 'atr2_rsi_slow', 'atr2_rsi_quick',
        'atr2_ma_quick', 'atr2_ma_slow', 'atr2_confirmation', 'atr2_confirmation_ma',
        'atr2_buy_signal', 'atr2_sell_signal', 'atr2_mlmi_ma', 'atr2_mlmi_cross_up',
        'atr2_mlmi_cross_down', 'atr2_volume_increase', 'atr2_volume_ma',
        'atr2_up_trend', 'atr2_down_trend', 'atr2_ma_cross_up', 'atr2_ma_cross_down',
        'atr2_trend', 'atr2_stop_loss', 'atr2_take_profit'
    ],

    'dynamic_macd_ha': [  # 22列 (MACD + Heikin Ashi + 反转信号)
        'macd', 'macd_signal', 'macd_hist', 'macd_ha_open', 'macd_ha_high',
        'macd_ha_low', 'macd_ha_close', 'macd_trend', 'macd_overbought',
        'macd_oversold', 'macd_bullish_reversal', 'macd_bearish_reversal',
        'macd_zero_cross_up', 'macd_zero_cross_down', 'macd_ha_swing_bullish',
        'macd_ha_swing_bearish', 'macd_hist_swing_bullish', 'macd_hist_swing_bearish',
        'macd_hist_cross_up', 'macd_hist_cross_down', 'macd_hist_turn_down',
        'macd_hist_turn_up'
    ],

    'linear_regression_zones': [  # 28列 (分形供需区 + 双时间框架)
        'linreg_slope', 'linreg_tf1_res_zone', 'linreg_tf1_sup_zone',
        'linreg_tf2_res_zone', 'linreg_tf2_sup_zone', 'linreg_tf1_fractal_up',
        'linreg_tf1_fractal_down', 'linreg_tf2_fractal_up', 'linreg_tf2_fractal_down',
        'linreg_supply_zone', 'linreg_demand_zone', 'linreg_price_enters_tf1_res',
        'linreg_price_enters_tf1_sup', 'linreg_price_test_res_as_support_tf1',
        'linreg_price_test_support_as_res_tf1', 'linreg_price_breaking_tf1_res',
        'linreg_price_breaking_tf1_sup', 'linreg_new_res_found_tf1',
        'linreg_new_sup_found_tf1', 'linreg_price_enters_tf2_res',
        'linreg_price_enters_tf2_sup', 'linreg_price_test_res_as_support_tf2',
        'linreg_price_test_support_as_res_tf2', 'linreg_price_breaking_tf2_res',
        'linreg_price_breaking_tf2_sup', 'linreg_new_res_found_tf2',
        'linreg_new_sup_found_tf2', 'linreg_trend'
    ],

    'volume_algo_profile': [  # 1列 (POC - Point of Control)
        'vol_prof_poc'
    ],

    'pivot_signals': [  # 17列 (Pivot交易系统 + 状态机)
        'pivot_vol_ma', 'pivot_atr', 'pivot_high', 'pivot_low',
        'pivot_topshift', 'pivot_botshift', 'pivot_nearsup', 'pivot_nearres',
        'pivot_longtrade', 'pivot_shorttrade', 'pivot_entry', 'pivot_sl1',
        'pivot_bullmaxprofpoint', 'pivot_bearmaxprofpoint', 'pivot_buy_signal',
        'pivot_sell_signal', 'pivot_maxprofitpoint'
    ],

    'general_parameters': [  # 35列 (EMA网格 + Wiggle Zone + 入场出场价格)
        'gp_tick_ema', 'gp_allowed_bid_price', 'gp_allowed_ask_price',
        'gp_in_wiggle_zone', 'gp_ema_0', 'gp_ema_mid', 'gp_ema_1',
        'gp_ema_band_lower', 'gp_ema_band_upper', 'gp_initial_entry_price_short',
        'gp_next_reentry_price_long', 'gp_next_reentry_price_short',
        'gp_close_price_long', 'gp_close_price_short', 'gp_long_unstuck_close_price',
        'gp_short_unstuck_close_price', 'gp_ema_02', 'gp_ema_mid2', 'gp_ema_12',
        'gp_ema_band_lower2', 'gp_ema_band_upper2', 'gp_initial_entry_price_long',
        'gp_next_reentry_price_long1', 'gp_next_reentry_price_short1',
        'gp_close_price_long1', 'gp_close_price_short1', 'gp_long_unstuck_close_price1',
        'gp_short_unstuck_close_price1', 'gp_long_entry', 'gp_short_entry',
        'gp_long_exit', 'gp_short_exit', 'gp_position', 'gp_near_long_entry',
        'gp_near_short_entry'
    ]
}

# 指标描述
INDICATOR_DESCRIPTIONS = {
    'ai_supertrend': 'KNN预测趋势线（机器学习增强）',
    'market_structure_fvg': 'ICT市场结构与公允价值缺口',
    'ai_momentum_index': '2D KNN动量指数（机器学习增强）',
    'pd_array_breaker': 'ICT溢价/折价数组与突破块',
    'atr2_signals': '增强ATR信号与MLMI指数',
    'dynamic_macd_ha': '动态MACD与Heikin Ashi平滑',
    'linear_regression_zones': '线性回归带与供需区检测',
    'volume_algo_profile': '成交量分布算法（POC/VAH/VAL）',
    'pivot_signals': '枢轴点突破检测',
    'general_parameters': '通用参数索引'
}

# 预构建指标到分类的反向映射（避免每次查询时线性搜索）
INDICATOR_TO_CATEGORY = {
    indicator: category
    for category, indicators in PYSFG_CATEGORIES.items()
    for indicator in indicators
}


# ==================================================
# 辅助函数
# ==================================================

def create_nan_dataframe(index: pd.Index, indicator_name: str) -> pd.DataFrame:
    """
    创建NaN填充的DataFrame（用于指标计算失败时的回退）

    Args:
        index: DataFrame的索引
        indicator_name: 指标名称

    Returns:
        NaN填充的DataFrame
    """
    columns = OUTPUT_COLUMNS.get(indicator_name, [f'{indicator_name}_out'])
    return pd.DataFrame(index=index, columns=columns, data=np.nan)


# ==================================================
# pySFG指标注册中心
# ==================================================

class PySFGFactorRegistry:
    """
    pySFG指标注册中心

    与FreqtradeFactorRegistry保持接口一致，便于数据生成脚本统一调用。

    使用示例：
        >>> registry = PySFGFactorRegistry()
        >>>
        >>> # 查询可用指标
        >>> available = registry.list_indicators()
        >>> print(f"可用指标: {len(available)}个")
        >>>
        >>> # 计算单个指标
        >>> result = registry.compute_indicator(df, 'ai_supertrend')
        >>> print(f"输出列: {result.columns.tolist()}")
        >>>
        >>> # 计算所有指标
        >>> all_results = registry.compute_all_indicators(df)
        >>> print(f"总特征维度: {sum(len(cols) for cols in all_results.values())}")
        >>>
        >>> # 查询元数据
        >>> metadata = registry.get_metadata('ai_supertrend')
        >>> print(f"最小K线数: {metadata['min_bars']}")
    """

    def __init__(self):
        """初始化注册中心"""
        self._indicator_modules = {}
        self._initialized = False
        self._load_lock = threading.Lock()

        logger.debug("PySFGFactorRegistry 初始化完成")

    def _lazy_load_indicators(self):
        """延迟加载pySFG指标模块（线程安全）"""
        if self._initialized:
            return

        with self._load_lock:
            # Double-check locking pattern
            if self._initialized:
                return

            try:
                # ✅ 修复：导入pySFG指标类（而不是模块）
                from sfg_auto_trading.indicators.ai_supertrend import AISuperTrend
                from sfg_auto_trading.indicators.market_structure_fvg import MarketStructureFVG
                from sfg_auto_trading.indicators.ai_momentum_index import AIMomentumIndex
                from sfg_auto_trading.indicators.pd_array_breaker import PDArrayBreaker
                from sfg_auto_trading.indicators.atr2_signals import ATR2Signals
                from sfg_auto_trading.indicators.dynamic_macd_ha import DynamicMACDHA
                from sfg_auto_trading.indicators.linear_regression_zones import LinearRegressionZones
                from sfg_auto_trading.indicators.volume_algo_profile import VolumeAlgoProfile
                from sfg_auto_trading.indicators.pivot_signals import PivotSignals
                from sfg_auto_trading.indicators.general_parameters import GeneralParameters

                # 注册指标类（映射到类对象，可直接调用）
                self._indicator_modules = {
                    'ai_supertrend': AISuperTrend,
                    'market_structure_fvg': MarketStructureFVG,
                    'ai_momentum_index': AIMomentumIndex,
                    'pd_array_breaker': PDArrayBreaker,
                    'atr2_signals': ATR2Signals,
                    'dynamic_macd_ha': DynamicMACDHA,
                    'linear_regression_zones': LinearRegressionZones,
                    'volume_algo_profile': VolumeAlgoProfile,
                    'pivot_signals': PivotSignals,
                    'general_parameters': GeneralParameters
                }

                self._initialized = True
                logger.info(f"✅ 成功加载 {len(self._indicator_modules)} 个pySFG指标模块")

            except ImportError as e:
                logger.error(f"❌ pySFG指标模块导入失败: {e}")
                logger.error(f"   请确认pySFG路径: {PYSFG_PATH}")
                raise RuntimeError(f"pySFG指标模块加载失败: {e}")

    def list_indicators(self) -> List[str]:
        """
        列出所有可用的pySFG指标

        Returns:
            指标名称列表
        """
        self._lazy_load_indicators()
        return list(self._indicator_modules.keys())

    def get_indicator_by_category(self, category: str) -> List[str]:
        """
        根据分类获取指标列表

        Args:
            category: 分类名称（'knn_ml', 'ict_structure', 'traditional'）

        Returns:
            该分类下的指标列表
        """
        if category not in PYSFG_CATEGORIES:
            raise ValueError(f"未知分类: {category}，可用分类: {list(PYSFG_CATEGORIES.keys())}")

        return PYSFG_CATEGORIES[category]

    def compute_indicator(
        self,
        df: pd.DataFrame,
        indicator_name: str,
        params: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        计算单个pySFG指标

        Args:
            df: OHLCV数据（必须包含open, high, low, close, volume列）
            indicator_name: 指标名称
            params: 自定义参数（可选，使用默认参数如果未提供）

        Returns:
            包含指标输出列的DataFrame

        Raises:
            ValueError: 指标名称不存在或数据不足
        """
        self._lazy_load_indicators()

        if indicator_name not in self._indicator_modules:
            raise ValueError(
                f"未知指标: {indicator_name}，可用指标: {self.list_indicators()}"
            )

        # 检查最小K线数
        min_bars = MIN_BARS_REQUIRED[indicator_name]
        if len(df) < min_bars:
            raise ValueError(
                f"数据不足: {indicator_name} 需要至少 {min_bars} 根K线，当前仅有 {len(df)} 根"
            )

        # 合并参数
        indicator_params = DEFAULT_PARAMS.get(indicator_name, {}).copy()
        if params:
            indicator_params.update(params)

        # 调用指标计算函数
        indicator_class = self._indicator_modules[indicator_name]

        try:
            # ✅ 修复：实例化指标类（pySFG指标是类，不是模块）
            indicator_instance = indicator_class(params=indicator_params)

            # 调用实例的 compute 方法
            result_df = indicator_instance.compute(df, context=None)

            # ✅ 修复 #1: 验证输出列名与元数据一致
            result_cols = set(result_df.columns) - {'open', 'high', 'low', 'close', 'volume', 'date', 'timestamp'}
            expected_cols = set(OUTPUT_COLUMNS[indicator_name])

            if result_cols != expected_cols:
                missing = expected_cols - result_cols
                extra = result_cols - expected_cols
                logger.warning(
                    f"⚠️ 列名不匹配: {indicator_name}\n"
                    f"  缺失列: {missing}\n"
                    f"  额外列: {extra}"
                )

            logger.debug(f"✓ 计算完成: {indicator_name}, 输出列: {result_df.columns.tolist()}")
            return result_df

        except Exception as e:
            logger.error(f"❌ 计算失败: {indicator_name} - {e}", exc_info=True)
            # 返回NaN填充的DataFrame（避免中断整个流程）
            logger.warning(f"⚠️  返回NaN填充的DataFrame: {indicator_name}")
            return create_nan_dataframe(df.index, indicator_name)

    def compute_all_indicators(
        self,
        df: pd.DataFrame,
        enabled_indicators: Optional[List[str]] = None,
        params_dict: Optional[Dict[str, Dict[str, Any]]] = None,
        show_progress: bool = True,
        progress_desc: str = "计算指标"
    ) -> Dict[str, pd.DataFrame]:
        """
        计算所有（或指定的）pySFG指标

        Args:
            df: OHLCV数据
            enabled_indicators: 启用的指标列表（None表示全部）
            params_dict: 每个指标的参数字典（可选）
            show_progress: 是否显示进度条
            progress_desc: 进度条描述

        Returns:
            {indicator_name: result_df} 的字典
        """
        from tqdm import tqdm

        self._lazy_load_indicators()

        if enabled_indicators is None:
            enabled_indicators = self.list_indicators()

        params_dict = params_dict or {}
        results = {}

        logger.info(f"⏳ 开始计算 {len(enabled_indicators)} 个pySFG指标...")

        # 添加tqdm进度条
        iterator = tqdm(
            enabled_indicators,
            desc=progress_desc,
            unit="指标",
            leave=False,
            ncols=100,
            disable=not show_progress
        ) if show_progress else enabled_indicators

        for indicator_name in iterator:
            try:
                if show_progress and isinstance(iterator, tqdm):
                    iterator.set_postfix_str(f"{indicator_name}")

                logger.debug(f"  → 计算中: {indicator_name}")
                params = params_dict.get(indicator_name, None)
                result_df = self.compute_indicator(df, indicator_name, params)
                results[indicator_name] = result_df
                logger.debug(f"  ✓ 完成: {indicator_name} ({len(OUTPUT_COLUMNS.get(indicator_name, []))}维)")

            except Exception as e:
                logger.error(f"❌ 跳过指标 {indicator_name}: {e}")
                # 添加NaN填充的DataFrame
                results[indicator_name] = create_nan_dataframe(df.index, indicator_name)

        total_dims = sum(len(OUTPUT_COLUMNS.get(name, [])) for name in results.keys())
        logger.info(f"✅ 计算完成: {len(results)}/{len(enabled_indicators)} 个指标，总维度: {total_dims}")

        return results

    def get_metadata(self, indicator_name: str) -> Dict[str, Any]:
        """
        获取指标元数据

        Args:
            indicator_name: 指标名称

        Returns:
            元数据字典，包含：
            - name: 指标名称
            - description: 指标描述
            - category: 所属分类
            - min_bars: 最小K线需求
            - output_columns: 输出列名列表
            - default_params: 默认参数
        """
        if indicator_name not in self.list_indicators():
            raise ValueError(f"未知指标: {indicator_name}")

        # 使用预构建的反向映射查找分类（O(1)而非O(n)）
        category = INDICATOR_TO_CATEGORY.get(indicator_name)

        return {
            'name': indicator_name,
            'description': INDICATOR_DESCRIPTIONS.get(indicator_name, ''),
            'category': category,
            'min_bars': MIN_BARS_REQUIRED.get(indicator_name, 0),
            'output_columns': OUTPUT_COLUMNS.get(indicator_name, []),
            'default_params': DEFAULT_PARAMS.get(indicator_name, {})
        }

    def get_total_dimensions(
        self,
        enabled_indicators: Optional[List[str]] = None
    ) -> int:
        """
        计算总特征维度

        Args:
            enabled_indicators: 启用的指标列表（None表示全部）

        Returns:
            总维度数
        """
        if enabled_indicators is None:
            enabled_indicators = self.list_indicators()

        total_dims = sum(
            len(OUTPUT_COLUMNS.get(name, []))
            for name in enabled_indicators
        )

        return total_dims

    def print_summary(self):
        """打印注册中心摘要信息"""
        self._lazy_load_indicators()

        print("=" * 60)
        print("📊 pySFG指标注册中心摘要")
        print("=" * 60)

        for category, indicators in PYSFG_CATEGORIES.items():
            print(f"\n【{category}】（{len(indicators)}个）")
            for name in indicators:
                metadata = self.get_metadata(name)
                dims = len(metadata['output_columns'])
                min_bars = metadata['min_bars']
                print(f"  • {name:25s} - {dims:2d}维，最小{min_bars:4d}根K线")

        total_dims = self.get_total_dimensions()
        print(f"\n总计: {len(self.list_indicators())} 个指标，{total_dims} 维特征")

        # 对比Freqtrade
        freqtrade_dims = 588  # 12 TF × 49 dims/TF
        print(f"\n与Freqtrade对比:")
        print(f"  Freqtrade: 42个指标，588维特征")
        print(f"  pySFG:     10个指标，{total_dims * 12}维特征（12个时间框架）")
        print(f"  特征数减少: {(1 - total_dims * 12 / (588 + 2)) * 100:.1f}%")
        print("=" * 60)


# ==================================================
# 便捷函数
# ==================================================

# 全局单例实例和锁
_registry_instance: Optional[PySFGFactorRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> PySFGFactorRegistry:
    """
    获取pySFG指标注册中心单例（线程安全）

    Returns:
        PySFGFactorRegistry实例（全局单例）
    """
    global _registry_instance
    if _registry_instance is None:
        with _registry_lock:
            # Double-check locking
            if _registry_instance is None:
                _registry_instance = PySFGFactorRegistry()
    return _registry_instance


def compute_all_timeframes(
    aligned_dict: Dict[str, pd.DataFrame],
    registry: PySFGFactorRegistry,
    enabled_indicators: Optional[List[str]] = None,
    params_dict: Optional[Dict[str, Dict[str, Any]]] = None,
    show_progress: bool = True,
    pair: str = "BTC/USDT:USDT"
) -> Dict[str, pd.DataFrame]:
    """
    计算所有时间框架的pySFG指标

    Args:
        aligned_dict: {timeframe: ohlcv_df} 的时间对齐数据
        registry: pySFG注册中心实例
        enabled_indicators: 启用的指标列表（None表示全部）
        params_dict: 每个指标的参数字典
        show_progress: 是否显示进度
        pair: 币种名称（用于日志）

    Returns:
        {timeframe: ohlcv_with_indicators_df} 的字典
    """
    from tqdm import tqdm

    if enabled_indicators is None:
        enabled_indicators = registry.list_indicators()

    if show_progress:
        logger.info(f"[{pair}] 计算 {len(aligned_dict)} 个时间框架 × {len(enabled_indicators)} 个指标")

    result_dict = {}

    # 添加时间框架级进度条
    tf_iterator = tqdm(
        aligned_dict.items(),
        desc=f"[{pair[:3]}] TF进度",
        unit="TF",
        leave=False,
        ncols=100,
        disable=not show_progress
    ) if show_progress else aligned_dict.items()

    for tf, df in tf_iterator:
        if show_progress and isinstance(tf_iterator, tqdm):
            tf_iterator.set_postfix_str(f"{tf}")
            logger.debug(f"  [{pair}][{tf}] 开始计算...")

        # 计算所有指标（带指标级进度条）
        indicator_results = registry.compute_all_indicators(
            df,
            enabled_indicators,
            params_dict,
            show_progress=show_progress,
            progress_desc=f"[{pair[:3]}][{tf}] 指标"
        )

        # 合并OHLCV + 指标结果（使用pd.concat批量合并，避免逐列赋值）
        indicator_cols_list = []
        for indicator_name, indicator_df in indicator_results.items():
            # 仅提取指标输出列（排除OHLCV）
            output_cols = OUTPUT_COLUMNS.get(indicator_name, [])
            existing_cols = [c for c in output_cols if c in indicator_df.columns]
            if existing_cols:
                indicator_cols_list.append(indicator_df[existing_cols])

        if indicator_cols_list:
            combined_df = pd.concat([df] + indicator_cols_list, axis=1)
        else:
            combined_df = df.copy()

        result_dict[tf] = combined_df

        if show_progress:
            logger.debug(f"  ✓ [{pair}][{tf}] 完成，总列数: {len(combined_df.columns)}")

    if show_progress:
        logger.info(f"✅ [{pair}] 所有时间框架计算完成")

    return result_dict


# ==================================================
# 主程序（测试）
# ==================================================

if __name__ == "__main__":
    # 测试注册中心
    logging.basicConfig(level=logging.INFO)

    registry = get_registry()
    registry.print_summary()

    print("\n✅ pySFG指标注册中心测试通过！")
