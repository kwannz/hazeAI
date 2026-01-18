"""
📘 Haze 指标参数预设
提供经过测试的指标参数组合，适用于不同市场环境和交易风格

主要功能：
1. 3 个核心指标的默认参数配置
2. 不同市场环境的参数预设（趋势、震荡、波动）
3. 不同时间周期的参数适配（1m/5m/15m/1h/4h/1d）
4. 策略组合预设（共振信号生成）

符合 Claude Code Agent glue coding 规范
"""

from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class IndicatorPresets:
    """
    指标参数预设管理器

    用法示例：
        # 获取默认参数
        params = IndicatorPresets.get_default('ai_supertrend')

        # 获取针对趋势市场的参数
        params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending')

        # 获取适配1小时K线的参数
        params = IndicatorPresets.get_preset('ai_supertrend', timeframe='1h')

        # 获取策略组合
        strategy = IndicatorPresets.get_strategy_combo('trend_following')
    """

    # ========================================================================
    # 1. 核心指标默认参数（基于 pySFG 官方默认值）
    # ========================================================================

    _DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
        # AI SuperTrend（KNN 增强趋势跟踪）
        'ai_supertrend': {
            'atr_period': 20,           # ATR 周期
            'atr_factor': 1.5,          # ATR 倍数
            'ma_type': 'EMA',           # 移动平均类型 (SMA/EMA/WMA/RMA/VWMA)
            'ma_period': 20,            # MA 周期
            'knn_k': 1,                 # KNN 邻居数
            'knn_points': 30,           # KNN 回望点数
            'knn_price_len': 2,         # 价格平滑长度
            'knn_st_len': 90,           # SuperTrend 平滑长度
            'ai_signals': True,         # 启用 AI 信号
        },

        # Market Structure FVG（市场结构 + Fair Value Gap）
        'market_structure_fvg': {
            'swing_length': 20,         # Swing 检测长度
            'bos_confirmation': 'Candle Close',  # BOS 确认类型
            'show_choch': True,         # 显示 CHoCH（Change of Character）
            'show_fvg': False,          # 显示 FVG（Fair Value Gap）
            'fvg_history': 7,           # FVG 历史记录数
            'is_mitigated_fvg_to_reduce': True,  # 已缓解的 FVG 减少显示
            'max_swing_history': 50,   # 最大 Swing 历史记录
            'max_fvg_history': 20,     # 最大 FVG 历史记录
        },

        # PD Array Breaker（ICT Premium/Discount + Breaker Blocks）
        'pd_array_breaker': {
            'length': 5,                # Breaker Block 检测长度
            'min_body_ratio': 0.6,      # 最小实体比例（过滤小实体K线）
            'use_reversal_check': True, # 使用反转检查
            'pd_array_lookback': 50,    # PD Array 回望周期
            'breaker_candle_only_body': False,  # 仅使用K线实体
            'breaker_candle_2last': False,      # 使用倒数第2根K线
            'till_first_break': True,   # 直到首次突破
            'only_when_in_pd_array': False,  # 仅在 PD Array 内
            # Fibonacci 扩展比例
            'r1a': 1.0, 'r2a': 2.0,
            'r1b': 1.0, 'r2b': 3.0,
            'r1c': 1.0, 'r2c': 4.0,
            'scalp_mode': False,        # 剥头皮模式
        },

        # Dynamic MACD HA（动态 MACD + Heikin Ashi）
        'dynamic_macd_ha': {
            'fast_length': 12,          # 快速EMA长度
            'slow_length': 26,          # 慢速EMA长度
            'signal_length': 9,         # 信号线长度
            'use_heikin_ashi': True,    # 使用 Heikin Ashi
        },

        # Volume Algo Profile（成交量分布 POC/VAH/VAL）
        'volume_algo_profile': {
            'lookback': 100,            # 回望周期
            'value_area_pct': 0.70,     # 价值区百分比（70%）
            'num_rows': 24,             # 价格区间行数
        },

        # AI Momentum Index（2D KNN 动量指数）
        'ai_momentum_index': {
            'rsi_period': 14,           # RSI 周期
            'roc_period': 9,            # ROC（变化率）周期
            'knn_k': 8,                 # KNN 邻居数
            'knn_lookback': 100,        # KNN 回望点数
        },

        # Linear Regression Zones（线性回归 + 供需区）
        'linear_regression_zones': {
            'lr_length': 50,            # 线性回归长度
            'lr_std_dev': 2.0,          # 标准差倍数
            'zone_strength': 3,         # 供需区强度（最少触及次数）
        },

        # Pivot Signals（Pivot 突破信号）
        'pivot_signals': {
            'pivot_lookback': 5,        # Pivot 回望周期
            'pivot_threshold': 0.001,   # 突破阈值（相对价格）
        },

        # ATR2 Signals（增强型 ATR 信号）
        'atr2_signals': {
            'atr_period': 14,           # ATR 周期
            'atr_multiplier': 1.0,      # ATR 倍数
            'ema_period': 50,           # EMA 周期
        },

        # General Parameters（通用参数索引）
        'general_parameters': {
            'ema_period': 50,           # EMA 周期
            'atr_period': 14,           # ATR 周期
        },
    }

    # ========================================================================
    # 2. 市场环境预设参数（Trending / Ranging / Volatile）
    # ========================================================================

    _MARKET_ENV_PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
        # 趋势市场（更长周期、更宽止损）
        'trending': {
            'ai_supertrend': {
                'atr_period': 30,       # 更长的 ATR 周期（减少噪音）
                'atr_factor': 2.0,      # 更宽的止损带
                'ma_period': 30,
                'knn_st_len': 120,      # 更平滑的趋势线
            },
            'market_structure_fvg': {
                'swing_length': 30,     # 更长的 Swing 检测
                'fvg_history': 10,
            },
            'pd_array_breaker': {
                'length': 10,           # 更长的 Breaker 检测
                'pd_array_lookback': 100,
            },
        },

        # 震荡市场（更短周期、更敏感信号）
        'ranging': {
            'ai_supertrend': {
                'atr_period': 14,       # 标准 ATR 周期
                'atr_factor': 1.0,      # 更紧的止损带
                'ma_period': 14,
                'knn_st_len': 60,
            },
            'market_structure_fvg': {
                'swing_length': 10,     # 更短的 Swing 检测
                'fvg_history': 5,
                'show_fvg': True,       # 在震荡市中 FVG 更重要
            },
            'pd_array_breaker': {
                'length': 3,            # 更短的 Breaker 检测
                'pd_array_lookback': 30,
                'scalp_mode': True,     # 剥头皮模式
            },
        },

        # 波动市场（中等周期、动态调整）
        'volatile': {
            'ai_supertrend': {
                'atr_period': 20,
                'atr_factor': 2.5,      # 更宽的止损（适应大波动）
                'ma_period': 20,
                'knn_st_len': 90,
            },
            'market_structure_fvg': {
                'swing_length': 15,
                'fvg_history': 7,
            },
            'pd_array_breaker': {
                'length': 5,
                'pd_array_lookback': 50,
                'min_body_ratio': 0.5,  # 接受更多K线形态
            },
        },
    }

    # ========================================================================
    # 3. 时间周期适配参数（1m/5m/15m/1h/4h/1d）
    # ========================================================================

    _TIMEFRAME_PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
        # 1 分钟（超短线）
        '1m': {
            'ai_supertrend': {
                'atr_period': 10,
                'knn_points': 20,
                'knn_st_len': 30,
            },
            'market_structure_fvg': {
                'swing_length': 5,
                'fvg_history': 3,
            },
        },

        # 5 分钟（短线）
        '5m': {
            'ai_supertrend': {
                'atr_period': 14,
                'knn_points': 30,
                'knn_st_len': 60,
            },
            'market_structure_fvg': {
                'swing_length': 10,
                'fvg_history': 5,
            },
        },

        # 15 分钟（日内）
        '15m': {
            'ai_supertrend': {
                'atr_period': 20,
                'knn_points': 30,
                'knn_st_len': 90,
            },
            'market_structure_fvg': {
                'swing_length': 20,
                'fvg_history': 7,
            },
        },

        # 1 小时（中线）
        '1h': {
            'ai_supertrend': {
                'atr_period': 20,
                'knn_points': 50,
                'knn_st_len': 120,
            },
            'market_structure_fvg': {
                'swing_length': 30,
                'fvg_history': 10,
            },
        },

        # 4 小时（波段）
        '4h': {
            'ai_supertrend': {
                'atr_period': 30,
                'knn_points': 60,
                'knn_st_len': 150,
            },
            'market_structure_fvg': {
                'swing_length': 40,
                'fvg_history': 15,
            },
        },

        # 1 天（长线）
        '1d': {
            'ai_supertrend': {
                'atr_period': 40,
                'knn_points': 100,
                'knn_st_len': 200,
            },
            'market_structure_fvg': {
                'swing_length': 50,
                'fvg_history': 20,
            },
        },
    }

    # ========================================================================
    # 4. 策略组合预设（多指标共振）
    # ========================================================================

    _STRATEGY_COMBOS: Dict[str, Dict[str, Any]] = {
        # 趋势跟踪策略
        'trend_following': {
            'description': 'AI SuperTrend + MACD + Volume：强趋势跟踪',
            'indicators': [
                {'name': 'ai_supertrend', 'params': {'atr_period': 20, 'atr_factor': 1.5}},
                {'name': 'dynamic_macd_ha', 'params': {'fast_length': 12, 'slow_length': 26}},
                {'name': 'volume_algo_profile', 'params': {'lookback': 100}},
            ],
            'entry_rules': [
                'AI SuperTrend 上翻（direction=1）',
                'MACD 在零线上方且柱状图增长',
                '价格在 Volume POC 上方',
            ],
            'exit_rules': [
                'AI SuperTrend 下翻（direction=-1）',
                'MACD 死叉',
            ],
        },

        # 反转捕捉策略
        'reversal_capture': {
            'description': 'Market Structure CHoCH + FVG 回踩 + Momentum：高概率反转',
            'indicators': [
                {'name': 'market_structure_fvg', 'params': {'swing_length': 20, 'show_fvg': True}},
                {'name': 'ai_momentum_index', 'params': {'rsi_period': 14, 'knn_k': 8}},
                {'name': 'pivot_signals', 'params': {'pivot_lookback': 5}},
            ],
            'entry_rules': [
                'CHoCH 形成（趋势反转信号）',
                'FVG 回踩未突破（支撑/阻力）',
                'Momentum Index < -70（超卖）或 > 70（超买）',
                'Pivot 突破确认',
            ],
            'exit_rules': [
                'Momentum Index 回归中性区（-50 ~ 50）',
                'FVG 被完全缓解',
            ],
        },

        # 突破交易策略
        'breakout_trading': {
            'description': 'Breaker Block + Pivot + ATR2：供需突破',
            'indicators': [
                {'name': 'pd_array_breaker', 'params': {'length': 5, 'till_first_break': True}},
                {'name': 'pivot_signals', 'params': {'pivot_lookback': 5}},
                {'name': 'atr2_signals', 'params': {'atr_period': 14, 'atr_multiplier': 1.0}},
            ],
            'entry_rules': [
                'Breaker Block 被突破',
                'Pivot High/Low 突破',
                'ATR2 买入/卖出信号',
                '成交量放大（Volume > 1.5x 平均）',
            ],
            'exit_rules': [
                'ATR2 信号反转',
                '达到目标位（R:R ≥ 1:2）',
            ],
        },

        # 震荡套利策略
        'range_scalping': {
            'description': 'Linear Regression Zones + Volume Profile：震荡区间交易',
            'indicators': [
                {'name': 'linear_regression_zones', 'params': {'lr_length': 50, 'lr_std_dev': 2.0}},
                {'name': 'volume_algo_profile', 'params': {'lookback': 100}},
                {'name': 'pd_array_breaker', 'params': {'scalp_mode': True}},
            ],
            'entry_rules': [
                '价格触及 LR 下轨 + 接近 Volume VAL（做多）',
                '价格触及 LR 上轨 + 接近 Volume VAH（做空）',
                'PD Array 确认支撑/阻力',
            ],
            'exit_rules': [
                '价格回归 LR 中轨',
                '到达 Volume POC',
            ],
        },
    }

    # ========================================================================
    # 公共方法
    # ========================================================================

    @classmethod
    def get_default(cls, indicator_name: str) -> Dict[str, Any]:
        """
        获取指标的默认参数

        参数：
            indicator_name: 指标名称（如 'ai_supertrend'）

        返回：
            默认参数字典

        示例：
            >>> params = IndicatorPresets.get_default('ai_supertrend')
            >>> print(params['atr_period'])
            20
        """
        if indicator_name not in cls._DEFAULT_PARAMS:
            raise ValueError(
                f"未知指标: {indicator_name}. "
                f"可用指标: {list(cls._DEFAULT_PARAMS.keys())}"
            )

        return cls._DEFAULT_PARAMS[indicator_name].copy()

    @classmethod
    def get_preset(
        cls,
        indicator_name: str,
        market_env: Optional[str] = None,
        timeframe: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        获取预设参数（市场环境或时间周期）

        参数：
            indicator_name: 指标名称
            market_env: 市场环境（'trending' / 'ranging' / 'volatile'）
            timeframe: 时间周期（'1m' / '5m' / '15m' / '1h' / '4h' / '1d'）

        返回：
            合并后的参数字典（默认参数 + 预设覆盖）

        示例：
            >>> # 获取趋势市场的 AI SuperTrend 参数
            >>> params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending')

            >>> # 获取 1 小时周期的参数
            >>> params = IndicatorPresets.get_preset('ai_supertrend', timeframe='1h')

            >>> # 组合使用（市场环境 + 时间周期）
            >>> params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')
        """
        # 从默认参数开始
        params = cls.get_default(indicator_name)

        # 应用市场环境预设
        if market_env is not None:
            if market_env not in cls._MARKET_ENV_PRESETS:
                raise ValueError(
                    f"未知市场环境: {market_env}. "
                    f"可用环境: {list(cls._MARKET_ENV_PRESETS.keys())}"
                )

            env_preset = cls._MARKET_ENV_PRESETS[market_env].get(indicator_name, {})
            params.update(env_preset)

        # 应用时间周期预设
        if timeframe is not None:
            if timeframe not in cls._TIMEFRAME_PRESETS:
                raise ValueError(
                    f"未知时间周期: {timeframe}. "
                    f"可用周期: {list(cls._TIMEFRAME_PRESETS.keys())}"
                )

            tf_preset = cls._TIMEFRAME_PRESETS[timeframe].get(indicator_name, {})
            params.update(tf_preset)

        return params

    @classmethod
    def get_strategy_combo(cls, strategy_name: str) -> Dict[str, Any]:
        """
        获取策略组合配置

        参数：
            strategy_name: 策略名称
                - 'trend_following': 趋势跟踪
                - 'reversal_capture': 反转捕捉
                - 'breakout_trading': 突破交易
                - 'range_scalping': 震荡套利

        返回：
            策略配置字典，包含：
                - description: 策略描述
                - indicators: 指标配置列表
                - entry_rules: 入场规则列表
                - exit_rules: 出场规则列表

        示例：
            >>> combo = IndicatorPresets.get_strategy_combo('trend_following')
            >>> print(combo['description'])
            AI SuperTrend + MACD + Volume：强趋势跟踪

            >>> for ind_config in combo['indicators']:
            ...     print(ind_config['name'], ind_config['params'])
        """
        if strategy_name not in cls._STRATEGY_COMBOS:
            raise ValueError(
                f"未知策略: {strategy_name}. "
                f"可用策略: {list(cls._STRATEGY_COMBOS.keys())}"
            )

        return cls._STRATEGY_COMBOS[strategy_name].copy()

    @classmethod
    def list_presets(cls) -> Dict[str, List[str]]:
        """
        列出所有可用的预设类型

        返回：
            {预设类型: [选项列表]} 的字典

        示例：
            >>> presets = IndicatorPresets.list_presets()
            >>> print(presets)
            {
                'market_env': ['trending', 'ranging', 'volatile'],
                'timeframe': ['1m', '5m', '15m', '1h', '4h', '1d'],
                'strategy': ['trend_following', 'reversal_capture', ...]
            }
        """
        return {
            'market_env': list(cls._MARKET_ENV_PRESETS.keys()),
            'timeframe': list(cls._TIMEFRAME_PRESETS.keys()),
            'strategy': list(cls._STRATEGY_COMBOS.keys()),
        }


# Claude Agent 接入点：展示所有预设
if __name__ == "__main__":
    print("=" * 80)
    print("Haze 指标参数预设")
    print("=" * 80)

    # 1. 默认参数
    print("\n【1. 默认参数】")
    for indicator_name in IndicatorPresets._DEFAULT_PARAMS.keys():
        params = IndicatorPresets.get_default(indicator_name)
        print(f"\n  {indicator_name}:")
        for key, value in list(params.items())[:5]:  # 只显示前5个参数
            print(f"    - {key:20} = {value}")

    # 2. 市场环境预设
    print("\n【2. 市场环境预设】")
    for env_name in IndicatorPresets._MARKET_ENV_PRESETS.keys():
        print(f"\n  {env_name}:")
        env_indicators = IndicatorPresets._MARKET_ENV_PRESETS[env_name].keys()
        print(f"    适用指标: {', '.join(env_indicators)}")

    # 3. 时间周期预设
    print("\n【3. 时间周期预设】")
    print(f"  可用周期: {', '.join(IndicatorPresets._TIMEFRAME_PRESETS.keys())}")

    # 4. 策略组合
    print("\n【4. 策略组合】")
    for strategy_name, strategy_info in IndicatorPresets._STRATEGY_COMBOS.items():
        print(f"\n  {strategy_name}:")
        print(f"    描述: {strategy_info['description']}")
        print(f"    指标数: {len(strategy_info['indicators'])}")

    print("\n" + "=" * 80)
    print("使用示例:")
    print("  from haze.indicators.presets import IndicatorPresets")
    print("  params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')")
    print("  combo = IndicatorPresets.get_strategy_combo('trend_following')")
    print("=" * 80)
