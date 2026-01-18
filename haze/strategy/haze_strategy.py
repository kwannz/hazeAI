"""
📘 Haze Trading Strategy - SFG Indicators Integration
=====================================================

核心策略：基于 pySFG 指标的多维共振交易系统

三大核心指标：
1. AISuperTrend (ai_st_*) - AI增强型趋势跟踪
2. MarketStructureFVG (ms_*) - 市场结构 + FVG 分析
3. PDArrayBreaker (pd_*) - 供需区域突破

策略逻辑：
- 做多条件：至少2-3个指标确认多头信号
- 做空条件：至少2-3个指标确认空头信号（如启用）
- 动态止损：基于ATR动态调整止损位
- 风险管理：单笔风险≤2%，风险回报比≥1:2
"""

import numpy as np
import pandas as pd
from datetime import datetime
from pandas import DataFrame
from typing import Optional, Dict, Any
from functools import reduce

from freqtrade.strategy import (
    IStrategy,
    Trade,
    informative,
)
from freqtrade.enums import CandleType

# 导入 pySFG 指标
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# 添加 pySFG 路径（使用正确的导入方式）
sys.path.insert(0, str(project_root / 'pySFG'))

try:
    # 使用 sfg_auto_trading 包导入（这是正确的方式）
    from sfg_auto_trading.indicators.ai_supertrend import AISuperTrend
    from sfg_auto_trading.indicators.market_structure_fvg import MarketStructureFVG
    from sfg_auto_trading.indicators.pd_array_breaker import PDArrayBreaker
    from sfg_auto_trading.indicators.dynamic_macd_ha import DynamicMACDHA  # P1: 添加 MACD 指标
    from sfg_auto_trading.indicators.atr2_signals import ATR2Signals  # P3.1: 添加 ATR2 Signals
    from sfg_auto_trading.indicators.pivot_signals import PivotSignals  # P3.1: 添加 Pivot Signals
    # P3.3: 补充剩余 4 个指标，达到完整 10 指标集成
    from sfg_auto_trading.indicators.ai_momentum_index import AIMomentumIndex
    from sfg_auto_trading.indicators.volume_algo_profile import VolumeAlgoProfile
    from sfg_auto_trading.indicators.general_parameters import GeneralParameters
    from sfg_auto_trading.indicators.linear_regression_zones import LinearRegressionZones
    print("✓ Successfully imported pySFG indicators (all 10 indicators)")
except ImportError as e:
    print(f"✗ Warning: Could not import pySFG indicators: {e}")
    raise  # 如果导入失败，应该抛出错误而不是继续

# 导入适配器（使用绝对导入）
try:
    from haze.indicators.adapter import IndicatorAdapter
except ImportError:
    # 如果相对导入失败，尝试直接导入
    adapter_path = project_root / 'haze' / 'indicators'
    sys.path.insert(0, str(adapter_path))
    from adapter import IndicatorAdapter

from haze.indicators.ml_features import (
    add_distance_features,
    add_hazeai_timeframe_features,
    add_manual_mtf_features,
    build_mtf_context,
    compute_baseline_features,
    compute_manual_indicator_suite,
    ensure_timestamp_column,
    hazeai_output_columns,
    HAZEAI_HORIZONS,
    HAZEAI_TIMEFRAMES,
    merge_mark_funding_features,
)

from freqtrade.data.history.history_utils import load_pair_history


class HazeStrategy(IStrategy):
    """
    Haze 核心交易策略

    基于 pySFG 指标套件的多维度共振交易系统，遵循严格的风险控制原则。

    核心理念：
    - 仅在多个指标形成明确共振时入场
    - 严格的止损和风险管理
    - 动态调整止损位（基于ATR）
    - 优先风险控制，其次盈利
    """

    # ==================== 基础配置 ====================

    INTERFACE_VERSION = 3

    # 是否支持做空
    can_short: bool = False

    # 时间周期
    timeframe = '5m'

    # 启动所需K线数量（确保指标有足够数据）
    startup_candle_count: int = 2000  # P3.3: AI Momentum Index 需要 2000 根K线

    # 固定止损（5%）- 会被 custom_stoploss 动态调整
    stoploss = -0.05

    # 最小盈利目标（阶梯式止盈）
    minimal_roi = {
        "0": 0.10,   # 开仓后目标10%
        "30": 0.05,  # 30分钟后降至5%
        "60": 0.02,  # 60分钟后降至2%
    }

    # 追踪止损（可选）
    trailing_stop = False
    # trailing_stop_positive = 0.01
    # trailing_stop_positive_offset = 0.02

    # 仅处理新K线
    process_only_new_candles = True

    # 使用退出信号
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # 订单类型
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC"
    }

    # ==================== pySFG 指标参数 ====================

    # AI SuperTrend 参数
    ai_supertrend_params = {
        'ma_type': 'EMA',
        'length': 20,
        'atr_period': 20,
        'atr_factor': 1.5,
        'knn_k': 1,
        'knn_points': 30,
        'knn_price_len': 2,
        'knn_st_len': 90,
        'ai_signals': True
    }

    # Market Structure & FVG 参数
    market_structure_params = {
        'swing_length': 20,
        'bos_conf_type': 'Candle Close',
        'choch': True,
        'is_fvg_to_show': True,
        'fvg_history_nbr': 7,
        'is_mitigated_fvg_to_reduce': True
    }

    # PD Array & Breaker 参数
    pd_array_params = {
        'length': 5,
        'min_body_ratio': 0.6,
        'use_reversal_check': True,
        'pd_array_lookback': 50,
        'breaker_candle_only_body': False,
        'breaker_candle_2last': False,
        'till_first_break': True,
        'only_when_in_pd_array': False,
        'r1a': 1.0,
        'r2a': 2.0,
        'r1b': 1.0,
        'r2b': 3.0,
        'r1c': 1.0,
        'r2c': 4.0,
    }

    # Dynamic MACD + Heikin Ashi 参数（P1: 新增智能出场指标）
    dynamic_macd_params = {
        'fast_period': 12,
        'slow_period': 26,
        'signal_period': 9,
        'ha_smoothing': True,
    }

    # P3.1: ATR2 Signals 参数（精准入场点 + 自动止损止盈）
    atr2_signals_params = {
        'trend_length': 8,
        'smoothness': 20,
        'momentum_window': 20,
        'knn_data_amount': 30,
        'mlmi_enabled': True,
    }

    # P3.1: Pivot Signals 参数（波段交易 + 跟踪止损管理）
    pivot_signals_params = {
        'leftbars': 10,
        'rightbars': 10,
        'volume_ma_length': 20,
        'atr_multiplier': 1.0,  # SFG 手册推荐
        'enable_trailing_sl': True,
    }

    # P3.3: AI Momentum Index 参数（超买超卖反转识别）
    ai_momentum_params = {
        'k': 30,  # KNN 预测数据量
        'trend_length': 14,  # 动量计算周期
    }

    # P3.3: Volume Algorithm Profile 参数（成交量剖面分析）
    volume_profile_params = {
        'lookback': 100,  # 回顾周期
        'rows': 24,  # 垂直分辨率
        'width': 10,  # 条形宽度
        'gradient': True,  # 启用渐变
    }

    # P3.3: General Parameters 参数（EMA 通道 + 网格交易）
    general_params_params = {
        # 硬编码参数，无需额外配置
    }

    # P3.3: Linear Regression Zones 参数（多时间框架支撑/阻力）
    linear_regression_params = {
        'extend_to_next': True,  # 延伸区域到下一区域
        'extend_active_right': True,  # 活动区域向右延伸
        'show_labels': True,  # 显示时间框架标签
        'show_only_active': True,  # 仅显示活动区域
        'timeframe1': '15m',  # 第一时间框架
        'timeframe2': '1h',  # 第二时间框架
        'zone_count': 3,  # 每个时间框架的区域数量
        'volume_threshold': 1.5,  # 成交量阈值倍数
    }

    # ==================== 策略初始化 ====================

    def __init__(self, config: dict) -> None:
        super().__init__(config)

        # 初始化指标适配器
        self.adapter = IndicatorAdapter()

        # 初始化 pySFG 指标实例
        self.ai_supertrend = AISuperTrend(params=self.ai_supertrend_params)
        self.market_structure = MarketStructureFVG(params=self.market_structure_params)
        self.pd_array_breaker = PDArrayBreaker(params=self.pd_array_params)
        self.dynamic_macd = DynamicMACDHA(params=self.dynamic_macd_params)  # P1: 添加 MACD 指标实例
        self.atr2_signals = ATR2Signals(params=self.atr2_signals_params)  # P3.1: 添加 ATR2 Signals 实例
        self.pivot_signals = PivotSignals(params=self.pivot_signals_params)  # P3.1: 添加 Pivot Signals 实例
        # P3.3: 补充剩余 4 个指标实例，达到完整 10 指标集成
        self.ai_momentum = AIMomentumIndex(params=self.ai_momentum_params)
        self.volume_profile = VolumeAlgoProfile(params=self.volume_profile_params)
        self.general_params = GeneralParameters(params=self.general_params_params)
        self.linear_regression = LinearRegressionZones(params=self.linear_regression_params)

        # 日志输出
        self.logger = self.dp.logger if hasattr(self, 'dp') and self.dp else None
        self.m4_predictor = None
        self._m4_predictor_error = None
        self.m4_direction_predictor = None
        self._m4_direction_predictor_error = None
        self._m4_missing_output_logged = False
        self._m4_hazeai_horizons = None

    # ==================== 指标计算 ====================

    def informative_pairs(self):
        if not hasattr(self, "dp") or not self.dp:
            return []

        pairs = self.dp.current_whitelist()
        candle_type = self.config.get("candle_type_def", CandleType.FUTURES)
        informative = [(pair, "1m", candle_type) for pair in pairs]

        cfg = self._get_m4_config()
        if cfg.get("enabled", False):
            mark_tf = cfg.get("mark_timeframe", "1h")
            funding_tf = cfg.get("funding_timeframe", "1h")
            if cfg.get("include_mark", True):
                informative.extend((pair, mark_tf, CandleType.MARK) for pair in pairs)
            if cfg.get("include_funding", True):
                informative.extend((pair, funding_tf, CandleType.FUNDING_RATE) for pair in pairs)

        return informative

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        计算所有技术指标

        流程：
        1. 准备 DataFrame 格式
        2. 计算 AI SuperTrend
        3. 计算 Market Structure & FVG
        4. 计算 PD Array & Breaker
        5. 计算辅助指标（ATR、Volume等）

        Args:
            dataframe: OHLCV 数据
            metadata: 交易对信息

        Returns:
            包含所有指标的 DataFrame
        """

        # 添加 timestamp 列（如果不存在）
        dataframe = ensure_timestamp_column(dataframe)

        work_df = dataframe
        use_local_history = False

        pair = metadata.get("pair")
        if pair:
            local_df = self._load_local_ohlcv(pair, self.timeframe, CandleType.FUTURES)
            if not local_df.empty:
                max_date = work_df["date"].max()
                local_df = local_df.loc[local_df["date"] <= max_date]
                combined = (
                    pd.concat([local_df, work_df])
                    .drop_duplicates(subset=["date"])
                    .sort_values("date")
                )
                if len(combined) > len(work_df):
                    combined = combined.drop(columns=["timestamp"], errors="ignore")
                    work_df = ensure_timestamp_column(combined)
                    use_local_history = True

        # 数据量检查
        if len(work_df) < self.startup_candle_count:
            self._log(
                f"⚠ 数据量不足: {len(work_df)} < {self.startup_candle_count}",
                level='warning'
            )
            return dataframe

        # ==================== 1. pySFG 指标套件 ====================
        mtf_frames: dict[str, DataFrame] = {}
        max_date = dataframe["date"].max()
        required_tfs = {"1m", "1h"}
        hazeai_cfg = self._get_hazeai_config()
        if hazeai_cfg.get("enabled", False):
            required_tfs.update(hazeai_cfg.get("timeframes") or [])
        required_tfs.discard(self.timeframe)

        if hasattr(self, "dp") and self.dp and metadata.get("pair"):
            for tf in sorted(required_tfs):
                try:
                    tf_df = self.dp.get_pair_dataframe(metadata["pair"], tf)
                    if not tf_df.empty:
                        mtf_frames[tf] = tf_df
                except Exception as exc:
                    self._log(f"{tf} 数据加载失败: {exc}", level="warning")

        if metadata.get("pair"):
            for tf in sorted(required_tfs):
                existing_df = mtf_frames.get(tf)
                local_df = self._load_local_ohlcv(metadata["pair"], tf, CandleType.FUTURES)
                if not local_df.empty:
                    local_df = local_df.loc[local_df["date"] <= max_date]
                    if existing_df is None or existing_df.empty or len(local_df) > len(existing_df):
                        mtf_frames[tf] = local_df

        context = build_mtf_context(
            base_df=work_df,
            base_timeframe=self.timeframe,
            mtf_frames=mtf_frames,
        )

        try:
            work_df = compute_manual_indicator_suite(work_df, context=context)
            self._log("✓ pySFG 指标套件计算完成")
        except Exception as exc:
            self._log(f"✗ pySFG 指标套件计算失败: {exc}", level="error")

        # P3.3: 多时间框架特征（MTF）可能因数据不足失败（1h/12h+ 周期）
        # 用户要求：12h+ 除外，但 1h 数据不足也可接受（容忍降级）
        try:
            work_df = add_manual_mtf_features(work_df, base_timeframe=self.timeframe)
        except Exception as exc:
            self._log(f"⚠ 多周期特征计算失败（已跳过）: {exc}", level="warning")
            # 不中断流程，继续使用主时间框架的 10 个指标

        try:
            work_df = self._merge_mark_funding(work_df, metadata)
        except Exception as exc:
            self._log(f"✗ 资金费率/标记价合并失败: {exc}", level="warning")

        # ==================== 2. 基线特征 ====================
        fee_bps = float(self._get_m4_config().get("fee_bps", 4.0))
        work_df = compute_baseline_features(work_df, fee_bps=fee_bps)
        work_df = add_distance_features(work_df)

        hazeai_cfg = self._get_hazeai_config()
        if hazeai_cfg.get("enabled", False):
            hazeai_timeframes = tuple(hazeai_cfg.get("timeframes") or HAZEAI_TIMEFRAMES)
            work_df = add_hazeai_timeframe_features(
                work_df,
                base_timeframe=self.timeframe,
                timeframes=hazeai_timeframes,
                mtf_frames=mtf_frames,
                fee_bps=fee_bps,
            )

        # ==================== 3. 辅助指标 ====================

        # ATR（用于动态止损）
        work_df['atr'] = work_df['ai_st_atr'].copy() if 'ai_st_atr' in work_df.columns else 0

        # Volume MA（成交量确认）
        work_df['volume_ma'] = work_df['volume'].rolling(window=20).mean()

        # ==================== 6. 综合信号强度评分 ====================

        # 多头信号强度 [0-3]
        work_df['long_signal_strength'] = self._calculate_long_strength(work_df)

        # 空头信号强度 [0-3]（如启用做空）
        if self.can_short:
            work_df['short_signal_strength'] = self._calculate_short_strength(work_df)

        work_df = self._apply_m4_predictions(work_df, metadata)

        if use_local_history:
            new_cols = [col for col in work_df.columns if col not in dataframe.columns]
            if new_cols:
                merge_df = work_df[["date"] + new_cols].copy()
                dataframe = dataframe.merge(merge_df, on="date", how="left")
            else:
                dataframe = dataframe.copy()
        else:
            dataframe = work_df

        return dataframe

    # ==================== 信号强度计算 ====================

    def _calculate_long_strength(self, df: DataFrame) -> pd.Series:
        """
        计算多头信号强度（0-3分）

        评分标准：
        - AI SuperTrend 看涨：+1 分
        - Market Structure 看涨（BOS/CHoCH）：+1 分
        - PD Array 看涨（Breaker触发）：+1 分

        Returns:
            信号强度 Series [0, 1, 2, 3]
        """
        strength = pd.Series(0, index=df.index)

        # 1. AI SuperTrend 多头信号
        if 'ai_st_direction' in df.columns:
            # direction == -1 表示看涨
            ai_st_bullish = (df['ai_st_direction'] == -1)
            strength += ai_st_bullish.astype(int)

        # 2. Market Structure 多头信号
        if 'ms_trend' in df.columns and 'ms_bos' in df.columns:
            # 趋势为 bullish 且 BOS 发生
            ms_bullish = (df['ms_trend'] == 'bullish') | (df['ms_bos'] == True)
            strength += ms_bullish.astype(int)

        # 3. PD Array 多头信号
        if 'pd_bullish_breaker' in df.columns and 'pd_sign_up' in df.columns:
            # 检测到 Bullish Breaker 或 做多信号
            pd_bullish = (df['pd_bullish_breaker'] == True) | (df['pd_sign_up'] == True)
            strength += pd_bullish.astype(int)

        return strength

    def _calculate_short_strength(self, df: DataFrame) -> pd.Series:
        """
        计算空头信号强度（0-3分）

        评分标准：
        - AI SuperTrend 看跌：+1 分
        - Market Structure 看跌：+1 分
        - PD Array 看跌：+1 分

        Returns:
            信号强度 Series [0, 1, 2, 3]
        """
        strength = pd.Series(0, index=df.index)

        # 1. AI SuperTrend 空头信号
        if 'ai_st_direction' in df.columns:
            # direction == 1 表示看跌
            ai_st_bearish = (df['ai_st_direction'] == 1)
            strength += ai_st_bearish.astype(int)

        # 2. Market Structure 空头信号
        if 'ms_trend' in df.columns:
            ms_bearish = (df['ms_trend'] == 'bearish')
            strength += ms_bearish.astype(int)

        # 3. PD Array 空头信号
        if 'pd_bearish_breaker' in df.columns and 'pd_sign_dn' in df.columns:
            pd_bearish = (df['pd_bearish_breaker'] == True) | (df['pd_sign_dn'] == True)
            strength += pd_bearish.astype(int)

        return strength

    # ==================== 入场信号 ====================

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        P3.1 优化：扩展信号评分系统，集成 ATR2 和 Pivot 加权确认

        新评分体系：
        - 基础评分（0-3）= AI SuperTrend + Market Structure + PD Array
        - 加权确认（0-1）= ATR2 (0.5) + Pivot (0.5)
        - 最终评分 = 基础评分 + 加权确认（最高 4 分）

        做多条件（两种模式）：
        1. 标准共振：final_strength >= 2.0
        2. 强确认降低阈值：base_strength >= 1.5 AND (ATR2 OR Pivot 确认)

        Args:
            dataframe: 包含指标的 DataFrame
            metadata: 交易对信息

        Returns:
            包含 enter_long/enter_short 列的 DataFrame
        """

        # ==================== P3.1: 计算 ATR2 和 Pivot 加权确认 ====================

        # ATR2 确认信号（0 或 0.5）
        atr2_confirmation = pd.Series(0.0, index=dataframe.index)
        # 注意：由于 prefix='atr2'，列名是 atr2_atr2_buy_signal
        if 'atr2_atr2_buy_signal' in dataframe.columns:
            atr2_confirmation = (dataframe['atr2_atr2_buy_signal'] == True).astype(float) * 0.5
            atr2_count = atr2_confirmation.sum()
            self._log(f"   ATR2 确认信号: {atr2_count} 次")

        # Pivot 确认信号（0 或 0.5，需结合成交量）
        pivot_confirmation = pd.Series(0.0, index=dataframe.index)
        # 注意：Pivot 的信号列名是 pivot_buy_signal（由于 prefix='pivot'，变成 pivot_pivot_buy_signal）
        # 但实际上 Pivot 使用 pivot_longtrade > 0 表示买入
        if 'pivot_pivot_longtrade' in dataframe.columns:
            # Pivot 买入信号需结合成交量确认（高于均量 1.2 倍）
            pivot_with_volume = (
                (dataframe['pivot_pivot_longtrade'] > 0) &
                (dataframe['volume'] > dataframe['volume_ma'] * 1.2)
            )
            pivot_confirmation = pivot_with_volume.astype(float) * 0.5
            pivot_count = pivot_confirmation.sum()
            self._log(f"   Pivot 确认信号: {pivot_count} 次")

        # 最终信号强度 = 基础评分 + 加权确认
        final_long_strength = dataframe['long_signal_strength'] + atr2_confirmation + pivot_confirmation

        # 存储最终评分用于调试
        dataframe['final_long_strength'] = final_long_strength

        # ==================== 做多信号 ====================

        # 条件 1：标准共振（final_strength >= 2.0）
        condition_standard = (final_long_strength >= 2.0)

        # 条件 2：强确认降低阈值（base >= 1.5 AND 有确认）
        condition_lowered_threshold = (
            (dataframe['long_signal_strength'] >= 1.5) &
            ((atr2_confirmation > 0) | (pivot_confirmation > 0))
        )

        dataframe.loc[
            (
                # 核心：两种模式之一满足
                (condition_standard | condition_lowered_threshold)
                &
                # 成交量确认：当前成交量高于均量的1.2倍（过滤低成交量噪声）
                (dataframe['volume'] > dataframe['volume_ma'] * 1.2)
                &
                # AI SuperTrend 确认：价格在SuperTrend线上方
                (
                    (dataframe['close'] > dataframe['ai_st_supertrend'])
                    if 'ai_st_supertrend' in dataframe.columns
                    else True
                )
                &
                # 避免在空头信号强烈时入场
                (
                    (dataframe['short_signal_strength'] < 2)
                    if self.can_short and 'short_signal_strength' in dataframe.columns
                    else True
                )
                &
                # 基础条件：有成交量
                (dataframe['volume'] > 0)
                &
                # ML 预测过滤（如启用）
                (self._m4_entry_filter(dataframe, side="long"))
            ),
            'enter_long'
        ] = 1

        # 统计入场信号
        entry_count = (dataframe['enter_long'] == 1).sum()
        self._log(f"✓ 做多入场信号生成完成: {entry_count} 次")

        # ==================== 做空信号（如启用）====================

        if self.can_short:
            # ATR2 空头确认
            atr2_confirmation_short = pd.Series(0.0, index=dataframe.index)
            if 'atr2_atr2_sell_signal' in dataframe.columns:
                atr2_confirmation_short = (dataframe['atr2_atr2_sell_signal'] == True).astype(float) * 0.5

            # Pivot 空头确认
            pivot_confirmation_short = pd.Series(0.0, index=dataframe.index)
            if 'pivot_pivot_shorttrade' in dataframe.columns:
                pivot_with_volume_short = (
                    (dataframe['pivot_pivot_shorttrade'] > 0) &
                    (dataframe['volume'] > dataframe['volume_ma'] * 1.2)
                )
                pivot_confirmation_short = pivot_with_volume_short.astype(float) * 0.5

            # 最终空头信号强度
            final_short_strength = dataframe['short_signal_strength'] + atr2_confirmation_short + pivot_confirmation_short
            dataframe['final_short_strength'] = final_short_strength

            # 条件 1：标准共振
            condition_standard_short = (final_short_strength >= 2.0)

            # 条件 2：强确认降低阈值
            condition_lowered_threshold_short = (
                (dataframe['short_signal_strength'] >= 1.5) &
                ((atr2_confirmation_short > 0) | (pivot_confirmation_short > 0))
            )

            dataframe.loc[
                (
                    # 核心：两种模式之一满足
                    (condition_standard_short | condition_lowered_threshold_short)
                    &
                    # 成交量确认：高于均量的1.2倍
                    (dataframe['volume'] > dataframe['volume_ma'] * 1.2)
                    &
                    # AI SuperTrend 确认：价格在SuperTrend线下方
                    (
                        (dataframe['close'] < dataframe['ai_st_supertrend'])
                        if 'ai_st_supertrend' in dataframe.columns
                        else True
                    )
                    &
                    # 避免在多头信号强烈时入场
                    (dataframe['long_signal_strength'] < 2)
                    &
                    # 基础条件
                    (dataframe['volume'] > 0)
                    &
                    # ML 预测过滤（如启用）
                    (self._m4_entry_filter(dataframe, side="short"))
                ),
                'enter_short'
            ] = 1

            entry_count_short = (dataframe['enter_short'] == 1).sum()
            self._log(f"✓ 做空入场信号生成完成: {entry_count_short} 次")

        return dataframe

    # ==================== 出场信号 ====================

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        P1 优化：基于 DynamicMACDHA 的智能出场逻辑

        核心策略（根据 SFG 手册推荐）：
        "当动态MACD平均K线颜色变化时考虑退出"

        出场信号层次：
        1. 主要信号：MACD Histogram 转向 或 Heikin Ashi 反转
        2. 确认信号：MACD 趋势从 bullish 变为 bearish
        3. 强烈信号：MACD 穿越零线向下

        保留机制：
        - ROI 自动止盈（配置文件控制）
        - Trailing Stop 追踪止盈（配置文件控制）
        - 放宽 Stop Loss 到 -5%（仅作紧急止损）

        Args:
            dataframe: 包含指标的 DataFrame
            metadata: 交易对信息

        Returns:
            包含 exit_long/exit_short 列的 DataFrame
        """

        # ==================== 做多出场（MACD 反转信号）====================

        conditions_exit_long = []

        # 信号1：MACD Histogram 转向 或 Heikin Ashi 空头反转
        macd_reversal_signal = pd.Series(False, index=dataframe.index)

        if 'macd_hist_turn_down' in dataframe.columns:
            macd_reversal_signal |= (dataframe['macd_hist_turn_down'] == True)

        if 'macd_ha_swing_bearish' in dataframe.columns:
            macd_reversal_signal |= (dataframe['macd_ha_swing_bearish'] == True)

        if macd_reversal_signal.any():
            conditions_exit_long.append(macd_reversal_signal)
            self._log(f"   添加 MACD 反转信号（Histogram/HA）")

        # 信号2：MACD 趋势反转（从多头变空头，确认信号）
        if 'macd_trend' in dataframe.columns:
            macd_trend_reversal = (
                (dataframe['macd_trend'] == 'bearish') &  # 当前为空头
                (dataframe['macd_trend'].shift(1) == 'bullish')  # 前一根为多头（确认反转）
            )
            if macd_trend_reversal.any():
                conditions_exit_long.append(macd_trend_reversal)
                self._log(f"   添加 MACD 趋势反转信号")

        # 信号3：MACD 零线下穿（强烈空头信号）
        if 'macd_zero_cross_down' in dataframe.columns:
            macd_zero_cross = (dataframe['macd_zero_cross_down'] == True)
            if macd_zero_cross.any():
                conditions_exit_long.append(macd_zero_cross)
                self._log(f"   添加 MACD 零线下穿信号")

        # 应用出场条件（OR 逻辑，任一 MACD 信号触发即可）
        if len(conditions_exit_long) > 0:
            dataframe.loc[
                reduce(lambda x, y: x | y, conditions_exit_long) &
                (dataframe['volume'] > 0),
                'exit_long'
            ] = 1
            self._log(f"✓ MACD 做多出场信号已生成（{len(conditions_exit_long)} 种信号）")
        else:
            self._log(f"⚠ 未找到任何 MACD 出场信号列，请检查指标计算", level='warning')

        m4_exit_long = self._m4_exit_filter(dataframe, side="long")
        if m4_exit_long.any():
            dataframe.loc[m4_exit_long & (dataframe['volume'] > 0), 'exit_long'] = 1
            self._log("✓ m4promax 做多出场信号已生成")

        # ==================== 做空出场（MACD 反转信号）====================

        if self.can_short:
            conditions_exit_short = []

            # 信号1：MACD Histogram 转向 或 Heikin Ashi 多头反转
            macd_reversal_signal_short = pd.Series(False, index=dataframe.index)

            if 'macd_hist_turn_up' in dataframe.columns:
                macd_reversal_signal_short |= (dataframe['macd_hist_turn_up'] == True)

            if 'macd_ha_swing_bullish' in dataframe.columns:
                macd_reversal_signal_short |= (dataframe['macd_ha_swing_bullish'] == True)

            if macd_reversal_signal_short.any():
                conditions_exit_short.append(macd_reversal_signal_short)

            # 信号2：MACD 趋势反转（从空头变多头）
            if 'macd_trend' in dataframe.columns:
                macd_trend_reversal_short = (
                    (dataframe['macd_trend'] == 'bullish') &
                    (dataframe['macd_trend'].shift(1) == 'bearish')
                )
                if macd_trend_reversal_short.any():
                    conditions_exit_short.append(macd_trend_reversal_short)

            # 信号3：MACD 零线上穿
            if 'macd_zero_cross_up' in dataframe.columns:
                macd_zero_cross_short = (dataframe['macd_zero_cross_up'] == True)
                if macd_zero_cross_short.any():
                    conditions_exit_short.append(macd_zero_cross_short)

            # 应用出场条件
            if len(conditions_exit_short) > 0:
                dataframe.loc[
                    reduce(lambda x, y: x | y, conditions_exit_short) &
                    (dataframe['volume'] > 0),
                    'exit_short'
                ] = 1
                self._log(f"✓ MACD 做空出场信号已生成（{len(conditions_exit_short)} 种信号）")

            m4_exit_short = self._m4_exit_filter(dataframe, side="short")
            if m4_exit_short.any():
                dataframe.loc[m4_exit_short & (dataframe['volume'] > 0), 'exit_short'] = 1
                self._log("✓ m4promax 做空出场信号已生成")

        # ==================== P3.1: Pivot 最大利润线出场 ====================

        # 做多 Pivot 最大利润线出场
        # 注意：列名是 pivot_pivot_bullmaxprofpoint（由于 prefix='pivot'）
        if 'pivot_pivot_bullmaxprofpoint' in dataframe.columns:
            pivot_exit_long = (
                (dataframe['enter_long'] == 1) &
                ~dataframe['pivot_pivot_bullmaxprofpoint'].isna() &
                (dataframe['close'] >= dataframe['pivot_pivot_bullmaxprofpoint'])
            )
            if pivot_exit_long.any():
                dataframe.loc[pivot_exit_long, 'exit_long'] = 1
                pivot_exit_count = pivot_exit_long.sum()
                self._log(f"   添加 Pivot 最大利润线出场信号: {pivot_exit_count} 次")

        # 做空 Pivot 最大利润线出场（如启用）
        # 注意：列名是 pivot_pivot_bearmaxprofpoint
        if self.can_short and 'pivot_pivot_bearmaxprofpoint' in dataframe.columns:
            pivot_exit_short = (
                (dataframe['enter_short'] == 1) &
                ~dataframe['pivot_pivot_bearmaxprofpoint'].isna() &
                (dataframe['close'] <= dataframe['pivot_pivot_bearmaxprofpoint'])
            )
            if pivot_exit_short.any():
                dataframe.loc[pivot_exit_short, 'exit_short'] = 1
                pivot_exit_count_short = pivot_exit_short.sum()
                self._log(f"   添加 Pivot 最大利润线出场信号（空头）: {pivot_exit_count_short} 次")

        return dataframe

    # ==================== 动态止损 ====================

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs
    ) -> Optional[float]:
        """
        P2 优化：基于 SFG 手册推荐的动态 ATR 止损策略

        核心策略（根据 SFG_Indicators_Manual.md 第 353-356 行）：
        1. 根据 ATR2 信号计算的止损位置设置初始止损
        2. 使用跟踪止损保护利润（配置文件中启用）
        3. 根据 ATR 值动态调整，在波动性较大时扩大止损范围

        实施逻辑：
        - 初始止损：-2.0 * ATR（行业标准 ATR-based 止损）
        - 盈利 > 1.5%：收紧到 -1.5 * ATR（保护利润）
        - 盈利 > 3%：收紧到 -1.0 * ATR（锁定大部分利润）
        - 边界限制：最小 -2%，最大 -5%（防止极端情况）

        配合 Trailing Stop（config.json 中配置）：
        - trailing_stop: true
        - trailing_stop_positive: 0.005 (0.5%)
        - trailing_stop_positive_offset: 0.015 (1.5%)

        Args:
            pair: 交易对
            trade: 当前交易
            current_time: 当前时间
            current_rate: 当前价格
            current_profit: 当前盈利（百分比，0.01 = 1%）
            after_fill: 是否在订单成交后

        Returns:
            止损百分比（负数）或 None（使用配置文件默认值）
        """

        # 获取最新数据
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

        if dataframe is None or len(dataframe) == 0:
            self._log(f"⚠ [{pair}] 无法获取 DataFrame，使用默认止损", level='warning')
            return None

        # 获取最新 K 线的 ATR 值（AI SuperTrend 已计算）
        latest_row = dataframe.iloc[-1]
        atr = latest_row.get('atr', 0)

        if atr <= 0:
            self._log(f"⚠ [{pair}] ATR 无效 ({atr})，使用固定止损 -5%", level='warning')
            return -0.05

        # 计算当前价格的 ATR 百分比
        atr_pct = (atr / current_rate) if current_rate > 0 else 0

        if atr_pct <= 0:
            return -0.05

        # 动态止损策略（根据盈利情况调整 ATR 倍数）
        if current_profit > 0.03:  # 盈利 > 3%
            # 收紧止损，保护大部分利润
            atr_multiplier = 1.0
            self._log(f"  [{pair}] 盈利 {current_profit*100:.2f}% > 3%，收紧止损到 1.0*ATR")
        elif current_profit > 0.015:  # 盈利 > 1.5%
            # 适度收紧，保护利润
            atr_multiplier = 1.5
            self._log(f"  [{pair}] 盈利 {current_profit*100:.2f}% > 1.5%，收紧止损到 1.5*ATR")
        else:
            # 初始止损（保守，避免正常波动触发）
            atr_multiplier = 2.0

        stoploss = -atr_multiplier * atr_pct

        # 边界限制（根据 SFG 手册：在高波动时扩大止损范围）
        stoploss = max(stoploss, -0.05)  # 最大止损 -5%
        stoploss = min(stoploss, -0.02)  # 最小止损 -2%

        self._log(
            f"  [{pair}] 动态 ATR 止损: {stoploss*100:.2f}% "
            f"(ATR={atr:.2f}, 倍数={atr_multiplier}, 当前盈利={current_profit*100:.2f}%)"
        )

        # ==================== P3.1: ATR2 止损参考（仅记录对比，不实际使用）====================
        # 注意：ATR2 Signals 可能没有直接的 SL 输出列，这里仅作为预留功能
        # 未来可根据 ATR2 手册中的止损算法（1.0x ATR）来计算
        try:
            # 检查是否有 ATR2 的 ATR 值
            if 'atr2_atr2_atr' in latest_row and not pd.isna(latest_row['atr2_atr2_atr']):
                atr2_atr = latest_row['atr2_atr2_atr']
                # 根据 SFG 手册：ATR2 使用 1.0x ATR 作为止损
                atr2_sl_pct = -(atr2_atr / current_rate) if current_rate > 0 else -0.05
                self._log(
                    f"  [{pair}] ATR2 建议止损: {atr2_sl_pct*100:.2f}% (1.0x ATR) "
                    f"| 当前使用: {stoploss*100:.2f}% | 差异: {(atr2_sl_pct - stoploss)*100:.2f}%"
                )
        except Exception as e:
            # 静默处理，不影响主逻辑
            pass

        return stoploss

    # ==================== 辅助方法 ====================

    def _get_m4_config(self) -> Dict[str, Any]:
        if hasattr(self, "config") and isinstance(self.config, dict):
            return self.config.get("m4promax", {}) or {}
        return {}

    def _get_hazeai_config(self) -> Dict[str, Any]:
        return (self._get_m4_config().get("hazeai") or {})

    def _get_hazeai_output_prefix(self, cfg: Dict[str, Any]) -> str:
        hazeai_cfg = cfg.get("hazeai", {}) or {}
        return hazeai_cfg.get("output_prefix", "hazeai")

    def _get_hazeai_horizons(self, cfg: Dict[str, Any]) -> list[str]:
        hazeai_cfg = cfg.get("hazeai", {}) or {}
        horizons = hazeai_cfg.get("horizons") or list(HAZEAI_HORIZONS)
        return list(horizons)

    def _get_primary_hazeai_horizon(self, cfg: Dict[str, Any]) -> str:
        hazeai_cfg = cfg.get("hazeai", {}) or {}
        horizon = hazeai_cfg.get("entry_horizon")
        if horizon:
            return horizon
        horizons = self._get_hazeai_horizons(cfg)
        return horizons[0]

    def _get_datadir(self) -> Optional[Path]:
        datadir = self.config.get("datadir")
        if datadir:
            return Path(datadir)
        exchange_name = (self.config.get("exchange") or {}).get("name")
        if not exchange_name:
            return None
        base_userdir = Path(self.config.get("user_data_dir", "user_data"))
        return base_userdir / "data" / exchange_name

    def _load_local_ohlcv(
        self, pair: str, timeframe: str, candle_type: CandleType
    ) -> DataFrame:
        datadir = self._get_datadir()
        if datadir is None:
            return DataFrame()
        try:
            df = load_pair_history(
                pair=pair,
                timeframe=timeframe,
                datadir=datadir,
                candle_type=candle_type,
                fill_up_missing=False,
            )
        except Exception as exc:
            self._log(f"本地数据加载失败: {exc}", level="warning")
            return DataFrame()
        if not df.empty and "date" in df.columns:
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df

    def _merge_mark_funding(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cfg = self._get_m4_config()
        if not cfg.get("enabled", False):
            return dataframe

        mark_tf = cfg.get("mark_timeframe", "1h")
        funding_tf = cfg.get("funding_timeframe", "1h")
        include_mark = cfg.get("include_mark", True)
        include_funding = cfg.get("include_funding", True)

        mark_df = None
        funding_df = None

        if include_mark and hasattr(self, "dp") and self.dp and metadata.get("pair"):
            pair = metadata["pair"]
            try:
                mark_df = self.dp.get_pair_dataframe(
                    pair,
                    mark_tf,
                    candle_type=CandleType.MARK,
                )
            except Exception as exc:
                self._log(f"标记价数据加载失败: {exc}", level="warning")

        if include_funding and hasattr(self, "dp") and self.dp and metadata.get("pair"):
            pair = metadata["pair"]
            try:
                funding_df = self.dp.get_pair_dataframe(
                    pair,
                    funding_tf,
                    candle_type=CandleType.FUNDING_RATE,
                )
            except Exception as exc:
                self._log(f"资金费率数据加载失败: {exc}", level="warning")

        if metadata.get("pair"):
            pair = metadata["pair"]
            if include_mark and (mark_df is None or mark_df.empty):
                mark_df = self._load_local_ohlcv(pair, mark_tf, CandleType.MARK)
            if include_funding and (funding_df is None or funding_df.empty):
                funding_df = self._load_local_ohlcv(pair, funding_tf, CandleType.FUNDING_RATE)

        return merge_mark_funding_features(
            dataframe,
            mark_df=mark_df,
            funding_df=funding_df,
            fill_missing=True,
        )

    def _resolve_m4_model_dir(self, model_path: str) -> Path:
        model_dir = Path(model_path)
        if model_dir.is_absolute():
            return model_dir
        base_userdir = Path(self.config.get("user_data_dir", "user_data"))
        return base_userdir / model_dir

    def _maybe_load_m4_predictor(self) -> None:
        """
        Load m4promax predictor (single-head or multi-head based on config).

        Detects model type from metadata.json and loads appropriate predictor.
        """
        cfg = self._get_m4_config()
        if not cfg.get("enabled", False):
            return
        if self.m4_predictor or self._m4_predictor_error:
            return

        model_path = cfg.get("model_path")
        if not model_path:
            self._m4_predictor_error = "missing model_path"
            self._log("m4promax 已启用但未配置 model_path", level="warning")
            return

        model_dir = self._resolve_m4_model_dir(model_path)

        # Detect model type from metadata
        try:
            import json

            metadata_file = model_dir / "metadata.json"
            if not metadata_file.exists():
                self._m4_predictor_error = "metadata.json not found"
                self._log(f"m4promax 模型元数据缺失: {model_dir}", level="warning")
                return

            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            model_type = metadata.get("model_type", "mlx_mlp")
        except Exception as exc:
            self._m4_predictor_error = f"metadata read error: {exc}"
            self._log(f"m4promax 元数据读取失败: {exc}", level="warning")
            return

        # Load appropriate predictor based on model type
        try:
            if model_type == "mlx_multihead_mlp":
                from haze.models.multihead_predictor import MultiHeadPredictor

                self.m4_predictor = MultiHeadPredictor(
                    model_dir, feature_names=cfg.get("features")
                )
                horizon_label = getattr(self.m4_predictor.metadata, "direction_label", "")
                self._m4_hazeai_horizons = [horizon_label.split("_")[-1]] if horizon_label else None
                self._log(f"m4promax Multi-Head 模型加载完成: {model_dir}")
            elif model_type in {"hazeai", "mlx_hazeai"}:
                from haze.models.training.mlx_hazeai_trainer import HazeAIMlxPredictor

                self.m4_predictor = HazeAIMlxPredictor(model_dir)
                self._m4_hazeai_horizons = list(self.m4_predictor.metadata.horizons)
                self._log(f"m4promax HazeAI 模型加载完成: {model_dir}")
            else:
                from haze.models.m4promax import M4ProMaxPredictor

                self.m4_predictor = M4ProMaxPredictor(
                    model_dir, feature_names=cfg.get("features")
                )
                self._log(f"m4promax 模型加载完成: {model_dir}")
        except Exception as exc:
            self._m4_predictor_error = str(exc)
            self._log(f"m4promax 模型加载失败: {exc}", level="warning")

    def _apply_m4_predictions(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cfg = self._get_m4_config()
        if not cfg.get("enabled", False):
            return dataframe

        if cfg.get("backend") == "freqai":
            return self._apply_freqai_predictions(dataframe, cfg, metadata)

        self._maybe_load_m4_predictor()
        if not self.m4_predictor:
            return dataframe

        # Check if this is a multihead model
        from haze.models.multihead_predictor import MultiHeadPredictor
        from haze.models.training.mlx_hazeai_trainer import HazeAIMlxPredictor

        if isinstance(self.m4_predictor, HazeAIMlxPredictor):
            return self._apply_hazeai_predictions(dataframe, cfg, metadata)
        if isinstance(self.m4_predictor, MultiHeadPredictor):
            return self._apply_multihead_predictions(dataframe, cfg)
        else:
            # Apply single-head predictions (legacy support)
            output_col = cfg.get("output_column", "ml_pred")
            try:
                self.m4_predictor.predict_dataframe(dataframe, output_column=output_col)
            except Exception as exc:
                self._m4_predictor_error = str(exc)
                self.m4_predictor = None
                self._log(f"m4promax 预测失败: {exc}", level="warning")
        return dataframe

    def _apply_freqai_predictions(
        self, dataframe: DataFrame, cfg: Dict[str, Any], metadata: dict
    ) -> DataFrame:
        if not getattr(self, "freqai", None):
            self._log("freqai 未启用或未加载，跳过预测", level="warning")
            return dataframe

        try:
            dataframe = self.freqai.start(dataframe, metadata, self)
        except Exception as exc:
            self._log(f"freqai 预测失败: {exc}", level="warning")
            return dataframe

        output_prefix = self._get_hazeai_output_prefix(cfg)
        horizons = self._get_hazeai_horizons(cfg)

        for horizon in horizons:
            cols = hazeai_output_columns(horizon, prefix=output_prefix)
            ret_candidates = [cols["ret"], f"&-{cols['ret']}"]
            dir_candidates = [
                f"{output_prefix}_dir_{horizon}",
                f"&-{output_prefix}_dir_{horizon}",
            ]

            if cols["ret"] not in dataframe.columns:
                for cand in ret_candidates:
                    if cand in dataframe.columns:
                        dataframe[cols["ret"]] = dataframe[cand]
                        break

            if cols["bear"] not in dataframe.columns or cols["bull"] not in dataframe.columns:
                dir_col = None
                for cand in dir_candidates:
                    if cand in dataframe.columns:
                        dir_col = cand
                        break
                if dir_col is not None:
                    direction = dataframe[dir_col]
                    if direction.dtype == "object":
                        direction = direction.map(
                            {
                                "bear": 0,
                                "bearish": 0,
                                "neutral": 1,
                                "bull": 2,
                                "bullish": 2,
                            }
                        )
                    dataframe[cols["bear"]] = (direction == 0).astype(float)
                    dataframe[cols["neutral"]] = (direction == 1).astype(float)
                    dataframe[cols["bull"]] = (direction == 2).astype(float)

        return dataframe

    def _apply_multihead_predictions(
        self, dataframe: DataFrame, cfg: Dict[str, Any]
    ) -> DataFrame:
        """
        Apply multi-head model predictions (direction + return) to dataframe.

        Adds columns:
        - hazeai_dir_{h}_bear/neutral/bull
        - hazeai_ret_{h}
        """
        try:
            horizons = self._m4_hazeai_horizons or [self._get_primary_hazeai_horizon(cfg)]
            horizon = horizons[0]
            output_prefix = self._get_hazeai_output_prefix(cfg)
            cols = hazeai_output_columns(horizon, prefix=output_prefix)
            self.m4_predictor.predict_dataframe(
                dataframe,
                direction_prefix=f"{output_prefix}_dir_{horizon}",
                return_column=cols["ret"],
            )
        except Exception as exc:
            self._m4_predictor_error = str(exc)
            self.m4_predictor = None
            self._log(f"m4promax Multi-Head 预测失败: {exc}", level="warning")

        return dataframe

    def _apply_hazeai_predictions(
        self, dataframe: DataFrame, cfg: Dict[str, Any], metadata: dict
    ) -> DataFrame:
        try:
            output_prefix = self._get_hazeai_output_prefix(cfg)
            self.m4_predictor.predict_dataframe(
                dataframe,
                output_prefix=output_prefix,
                pair=metadata.get("pair"),
            )
        except Exception as exc:
            self._m4_predictor_error = str(exc)
            self.m4_predictor = None
            self._log(f"m4promax HazeAI 预测失败: {exc}", level="warning")

        return dataframe

    def _apply_m4_direction_predictions(self, dataframe: DataFrame) -> DataFrame:
        return dataframe

    def _has_multihead_predictions(self, dataframe: DataFrame) -> bool:
        """Check if dataframe has multihead prediction columns."""
        cfg = self._get_m4_config()
        horizon = self._get_primary_hazeai_horizon(cfg)
        output_prefix = self._get_hazeai_output_prefix(cfg)
        cols = hazeai_output_columns(horizon, prefix=output_prefix)
        return all(col in dataframe.columns for col in cols.values())

    def _m4_multihead_entry_filter(
        self, dataframe: DataFrame, *, cfg: Dict[str, Any], side: str
    ) -> pd.Series:
        """
        Apply multi-head model entry filtering with dual thresholds.

        Uses both direction probabilities and expected return for filtering:
        - Direction filter: checks if bullish/bearish probability exceeds threshold
        - Return filter: checks if expected return exceeds minimum threshold
        - Combination: applies AND/OR logic based on config

        Args:
            dataframe: DataFrame with multihead predictions
            cfg: m4promax config dict
            side: "long" or "short"

        Returns:
            Boolean Series indicating valid entry signals
        """
        multihead_cfg = cfg.get("multihead", {})
        output_prefix = self._get_hazeai_output_prefix(cfg)
        horizon = self._get_primary_hazeai_horizon(cfg)
        cols = hazeai_output_columns(horizon, prefix=output_prefix)

        dir_thresholds = multihead_cfg.get("direction_thresholds", {})
        ret_thresholds = multihead_cfg.get("return_thresholds", {})
        combination_logic = multihead_cfg.get("combination_logic", "AND").upper()

        use_direction = multihead_cfg.get("use_direction_for_entry", True)
        use_return = multihead_cfg.get("use_return_for_entry", True)

        # Initialize filter (start with all True)
        filter_result = pd.Series(True, index=dataframe.index)

        if side == "long":
            # Long entry filters
            if use_direction:
                bullish_prob_min = dir_thresholds.get("bullish_prob_min", 0.55)
                bearish_prob_max = dir_thresholds.get("bearish_prob_max", 0.25)

                direction_filter = (
                    dataframe[cols["bull"]].notna()
                    & (dataframe[cols["bull"]] >= bullish_prob_min)
                    & (dataframe[cols["bear"]] <= bearish_prob_max)
                )
            else:
                direction_filter = pd.Series(True, index=dataframe.index)

            if use_return:
                long_min = ret_thresholds.get("long_min", 0.005)
                return_filter = dataframe[cols["ret"]].notna() & (dataframe[cols["ret"]] >= long_min)
            else:
                return_filter = pd.Series(True, index=dataframe.index)

            # Combine filters
            if combination_logic == "AND":
                filter_result = direction_filter & return_filter
            elif combination_logic == "OR":
                filter_result = direction_filter | return_filter
            else:
                self._log(
                    f"Unknown combination_logic: {combination_logic}, using AND",
                    level="warning",
                )
                filter_result = direction_filter & return_filter

        elif side == "short":
            # Short entry filters
            if use_direction:
                bearish_prob_min = dir_thresholds.get("bearish_prob_min", 0.55)
                bullish_prob_max = dir_thresholds.get("bullish_prob_max", 0.25)

                direction_filter = (
                    dataframe[cols["bear"]].notna()
                    & (dataframe[cols["bear"]] >= bearish_prob_min)
                    & (dataframe[cols["bull"]] <= bullish_prob_max)
                )
            else:
                direction_filter = pd.Series(True, index=dataframe.index)

            if use_return:
                short_max = ret_thresholds.get("short_max", -0.005)
                return_filter = dataframe[cols["ret"]].notna() & (dataframe[cols["ret"]] <= short_max)
            else:
                return_filter = pd.Series(True, index=dataframe.index)

            # Combine filters
            if combination_logic == "AND":
                filter_result = direction_filter & return_filter
            elif combination_logic == "OR":
                filter_result = direction_filter | return_filter
            else:
                filter_result = direction_filter & return_filter

        return filter_result

    def _get_m4_task(self, cfg: Dict[str, Any]) -> str:
        task = cfg.get("prediction_task", "auto")
        if task in {"classification", "regression"}:
            return task
        if self.m4_predictor and getattr(self.m4_predictor, "metadata", None):
            return self.m4_predictor.metadata.task
        return "regression"

    def _get_m4_thresholds(self, cfg: Dict[str, Any]) -> Dict[str, float]:
        task = self._get_m4_task(cfg)
        if task == "classification":
            long_thr = cfg.get("prediction_long_threshold")
            short_thr = cfg.get("prediction_short_threshold")
            exit_thr = cfg.get("prediction_exit_threshold")
            if long_thr is None:
                long_thr = 0.55
            if short_thr is None:
                short_thr = 1.0 - long_thr
            if exit_thr is None:
                exit_thr = 0.5
        else:
            long_thr = cfg.get("prediction_long_threshold")
            short_thr = cfg.get("prediction_short_threshold")
            exit_thr = cfg.get("prediction_exit_threshold")
            if long_thr is None:
                long_thr = 0.0
            if short_thr is None:
                short_thr = -long_thr
            if exit_thr is None:
                exit_thr = 0.0
        return {"long": float(long_thr), "short": float(short_thr), "exit": float(exit_thr)}

    def _m4_entry_filter(self, dataframe: DataFrame, *, side: str) -> pd.Series:
        cfg = self._get_m4_config()
        if not cfg.get("use_prediction_entry", False):
            return pd.Series(True, index=dataframe.index)

        # Check if multihead model is being used
        multihead_cfg = cfg.get("multihead", {})
        if multihead_cfg.get("enabled", False) and self._has_multihead_predictions(dataframe):
            return self._m4_multihead_entry_filter(dataframe, cfg=cfg, side=side)

        # Legacy single-head model filtering
        output_col = cfg.get("output_column", "ml_pred")
        if output_col not in dataframe.columns:
            if not self._m4_missing_output_logged:
                self._log(f"m4promax 输出列缺失: {output_col}", level="warning")
                self._m4_missing_output_logged = True
            return pd.Series(False, index=dataframe.index)

        thresholds = self._get_m4_thresholds(cfg)
        preds = dataframe[output_col]
        if side == "long":
            return preds.notna() & (preds >= thresholds["long"])
        return preds.notna() & (preds <= thresholds["short"])

    def _m4_exit_filter(self, dataframe: DataFrame, *, side: str) -> pd.Series:
        cfg = self._get_m4_config()
        if not cfg.get("use_prediction_exit", False):
            return pd.Series(False, index=dataframe.index)

        output_col = cfg.get("output_column", "ml_pred")
        if output_col not in dataframe.columns:
            return pd.Series(False, index=dataframe.index)

        thresholds = self._get_m4_thresholds(cfg)
        preds = dataframe[output_col]
        if self._get_m4_task(cfg) == "classification":
            if side == "long":
                return preds.notna() & (preds <= thresholds["exit"])
            return preds.notna() & (preds >= (1.0 - thresholds["exit"]))
        if side == "long":
            return preds.notna() & (preds <= thresholds["exit"])
        return preds.notna() & (preds >= -thresholds["exit"])

    def _log(self, message: str, level: str = 'info') -> None:
        """
        统一日志输出

        Args:
            message: 日志内容
            level: 日志级别 (info/warning/error)
        """
        if self.logger:
            if level == 'warning':
                self.logger.warning(f"[HazeStrategy] {message}")
            elif level == 'error':
                self.logger.error(f"[HazeStrategy] {message}")
            else:
                self.logger.info(f"[HazeStrategy] {message}")
        else:
            print(f"[HazeStrategy] {message}")

    # ==================== 绘图配置（可选）====================

    plot_config = {
        'main_plot': {
            'ai_st_supertrend': {'color': 'blue', 'type': 'line'},
        },
        'subplots': {
            "Signal Strength": {
                'long_signal_strength': {'color': 'green'},
                'short_signal_strength': {'color': 'red'},
            },
            "ATR": {
                'atr': {'color': 'orange'},
            },
        }
    }


# ==================== 模块测试 ====================

if __name__ == "__main__":
    """
    策略模块测试

    用法：
        python haze_strategy.py
    """

    print("=" * 80)
    print("Haze Strategy - Module Test")
    print("=" * 80)

    # 创建测试配置
    test_config = {
        'stake_currency': 'USDT',
        'dry_run': True,
    }

    # 初始化策略
    strategy = HazeStrategy(config=test_config)

    print(f"\n策略名称: {strategy.__class__.__name__}")
    print(f"时间周期: {strategy.timeframe}")
    print(f"启动K线数: {strategy.startup_candle_count}")
    print(f"固定止损: {strategy.stoploss * 100}%")
    print(f"是否支持做空: {strategy.can_short}")

    print("\n指标实例:")
    print(f"  - AI SuperTrend: {strategy.ai_supertrend}")
    print(f"  - Market Structure: {strategy.market_structure}")
    print(f"  - PD Array Breaker: {strategy.pd_array_breaker}")

    print("\n" + "=" * 80)
    print("✓ Haze Strategy 模块加载成功")
    print("=" * 80)
