"""
ML feature helpers for Haze strategies.

Provides a reusable pipeline to compute baseline features and the pySFG
indicator suite used by local MLX training.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange.exchange_utils_timeframe import (
    timeframe_to_minutes,
    timeframe_to_resample_freq,
)

from haze.indicators.adapter import IndicatorAdapter
from haze.indicators.registry import get_indicator

from sfg_auto_trading.data.timeframe import align_series_to_timeframe, normalize_timeframe


_PY_SFG_MTF_CONTEXT_KEY = "mtf"
_PY_SFG_TF_CONTEXT_KEY = "timeframe"

_MANUAL_MID_TFS: tuple[str, ...] = ("1h", "4h")
_MANUAL_TOP_TF: str = "1d"
_MANUAL_TOP_TF2: str = "1w"
_MANUAL_1M_TF: str = "1m"

HAZEAI_TIMEFRAMES: tuple[str, ...] = (
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "6h",
    "8h",
    "12h",
    "1d",
)
HAZEAI_HORIZONS: tuple[str, ...] = HAZEAI_TIMEFRAMES
HAZEAI_DIR_LABELS: tuple[str, ...] = ("bear", "neutral", "bull")
HAZEAI_FEATURES: tuple[str, ...] = (
    "ret_1",
    "vol_48",
    "atr_pct",
    "volume_z_48",
    "trend_strength",
    "regime_id",
    "cost_bps",
    "liq_score",
    "price_vs_vwap_48",
    "basis",
    "funding_rate",
    "ai_st_direction",
    "ai_st_knn_prediction",
    "ai_st_atr",
    "ai_st_dist",
    "ai_st_trend_up",
    "ai_st_trend_down",
    "macd_hist",
    "macd_zero_cross_up",
    "macd_zero_cross_down",
    "macd_hist_turn_up",
    "macd_hist_turn_down",
    "ms_bos",
    "ms_choch",
    "ms_fvg_bullish",
    "ms_fvg_bearish",
    "ms_active_fvg_count",
    "pd_bb_dir",
    "pd_sign_up",
    "pd_sign_dn",
    "pd_bullish_breaker",
    "pd_bearish_breaker",
    "pd_premium_dist",
    "pd_equilibrium_dist",
    "pd_discount_dist",
    "atr2_confirmation",
    "atr2_mlmi",
    "atr2_buy_signal",
    "atr2_sell_signal",
    "atr2_up_trend",
    "atr2_down_trend",
    "atr2_volume_increase",
    "atr2_stop_dist",
    "atr2_tp_dist",
    "pivot_buy_signal",
    "pivot_sell_signal",
    "pivot_longtrade",
    "pivot_shorttrade",
    "pivot_entry_dist",
    "pivot_sl1_dist",
)


def _ensure_utc(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True)


def ensure_timestamp_column(df: DataFrame) -> DataFrame:
    if "timestamp" in df.columns:
        df = df.copy()
        df["timestamp"] = _ensure_utc(df["timestamp"])
        return df

    if "date" not in df.columns:
        raise ValueError("DataFrame missing 'date' column required to construct 'timestamp'.")

    df = df.copy()
    df["date"] = _ensure_utc(df["date"])
    df["timestamp"] = df["date"]
    return df


def resample_ohlcv(df: DataFrame, target_timeframe: str) -> DataFrame:
    df = df.copy()
    df["date"] = _ensure_utc(df["date"])
    df = df.set_index("date")

    rule = timeframe_to_resample_freq(target_timeframe)
    ohlcv = (
        df[["open", "high", "low", "close", "volume"]]
        .resample(rule, label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
    )
    ohlcv = ohlcv.dropna(subset=["open", "high", "low", "close"]).reset_index()
    return ensure_timestamp_column(ohlcv)


def merge_asof_feature(
    base_df: DataFrame,
    feature_df: DataFrame,
    *,
    value_column: str,
    output_column: str,
) -> DataFrame:
    base = base_df[["date"]].copy()
    base["date"] = _ensure_utc(base["date"])
    feature = feature_df[["date", value_column]].copy()
    feature["date"] = _ensure_utc(feature["date"])
    feature = feature.sort_values("date")
    base = base.sort_values("date")
    merged = pd.merge_asof(base, feature, on="date", direction="backward")
    base_df[output_column] = merged[value_column].to_numpy()
    return base_df


def merge_mark_funding_features(
    base_df: DataFrame,
    mark_df: DataFrame | None = None,
    funding_df: DataFrame | None = None,
    *,
    mark_price_column: str = "open",
    funding_rate_column: str = "open",
    fill_missing: bool = True,
) -> DataFrame:
    """
    Merge mark price and funding rate data into the base dataframe.

    When data is missing and fill_missing is True, defaults are:
      - mark_price = close
      - basis = 0.0
      - funding_rate = 0.0
    """
    df = base_df.copy()

    if mark_df is not None and not mark_df.empty:
        df = merge_asof_feature(
            df,
            mark_df,
            value_column=mark_price_column,
            output_column="mark_price",
        )
        df["basis"] = (df["mark_price"] - df["close"]) / df["close"].replace(0, np.nan)
    else:
        if fill_missing:
            df["mark_price"] = df["close"]
            df["basis"] = 0.0
        else:
            df["mark_price"] = np.nan
            df["basis"] = np.nan

    if funding_df is not None and not funding_df.empty:
        df = merge_asof_feature(
            df,
            funding_df,
            value_column=funding_rate_column,
            output_column="funding_rate",
        )
    else:
        df["funding_rate"] = 0.0 if fill_missing else np.nan

    return df


def compute_baseline_features(df: DataFrame, *, fee_bps: float) -> DataFrame:
    df = df.copy()

    close = df["close"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    volume = df["volume"].astype("float64")

    df["ret_1"] = close.pct_change()
    df["logret_1"] = np.log(close).diff()

    df["atr_pct"] = (high - low) / close.replace(0, np.nan)
    df["vol_48"] = df["logret_1"].rolling(window=48, min_periods=48).std()

    df["volume_ma_48"] = volume.rolling(window=48, min_periods=48).mean()
    df["volume_std_48"] = volume.rolling(window=48, min_periods=48).std()
    df["volume_z_48"] = (volume - df["volume_ma_48"]) / df["volume_std_48"].replace(0, np.nan)

    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=60, adjust=False).mean()
    df["trend_strength"] = (ema_fast - ema_slow) / close.replace(0, np.nan)

    trend_threshold = 0.0015
    high_vol_threshold = df["vol_48"].rolling(window=96, min_periods=96).median() * 1.5
    df["regime_id"] = 0
    df.loc[df["trend_strength"] > trend_threshold, "regime_id"] = 1
    df.loc[df["trend_strength"] < -trend_threshold, "regime_id"] = 2
    df.loc[df["vol_48"] > high_vol_threshold, "regime_id"] = 3

    spread_proxy_bps = df["atr_pct"].clip(lower=0) * 10_000.0 * 0.25
    liquidity_proxy = df["volume_ma_48"].clip(lower=1.0)
    impact_proxy_bps = (df["vol_48"].clip(lower=0) * 10_000.0) / np.sqrt(liquidity_proxy)
    df["cost_bps"] = float(fee_bps) + spread_proxy_bps + impact_proxy_bps

    df["liq_score"] = np.log1p(df["volume_ma_48"].clip(lower=0))

    typical_price = (high + low + close) / 3.0
    vwap_num = (typical_price * volume).rolling(window=48, min_periods=48).sum()
    vwap_den = volume.rolling(window=48, min_periods=48).sum().replace(0, np.nan)
    df["vwap_48"] = vwap_num / vwap_den
    df["price_vs_vwap_48"] = (close - df["vwap_48"]) / close.replace(0, np.nan)

    return df


def compute_distance_feature(
    df: DataFrame,
    *,
    level_col: str,
    output_col: str,
    base_col: str = "close",
) -> None:
    base = df[base_col].astype("float64")
    level = df[level_col].astype("float64")
    dist = (base - level).abs() / base.replace(0, np.nan)
    df[output_col] = dist.where(level.notna(), 0.0)


def build_mtf_context(
    *,
    base_df: DataFrame,
    base_timeframe: str,
    mtf_frames: Dict[str, DataFrame] | None = None,
) -> Dict[str, Any]:
    mtf: Dict[str, DataFrame] = {}

    if mtf_frames:
        for tf, df in mtf_frames.items():
            if df is None or df.empty:
                continue
            mtf[normalize_timeframe(tf)] = ensure_timestamp_column(df.copy())

    mtf[normalize_timeframe(_MANUAL_TOP_TF)] = resample_ohlcv(base_df, _MANUAL_TOP_TF)
    mtf[normalize_timeframe(_MANUAL_TOP_TF2)] = resample_ohlcv(base_df, _MANUAL_TOP_TF2)

    return {
        _PY_SFG_TF_CONTEXT_KEY: base_timeframe,
        _PY_SFG_MTF_CONTEXT_KEY: mtf,
    }


def compute_manual_indicator_suite(df: DataFrame, *, context: Dict[str, Any]) -> DataFrame:
    adapter = IndicatorAdapter()

    df = adapter.compute_indicator(df, get_indicator("ai_supertrend"), context=context)
    df = adapter.compute_indicator(df, get_indicator("atr2_signals"), context=context)
    df = adapter.compute_indicator(df, get_indicator("pivot_signals"), context=context)
    df = adapter.compute_indicator(df, get_indicator("ai_momentum_index"), context=context)
    df = adapter.compute_indicator(df, get_indicator("dynamic_macd_ha"), context=context)
    df = adapter.compute_indicator(df, get_indicator("market_structure_fvg"), context=context)
    df = adapter.compute_indicator(df, get_indicator("pd_array_breaker"), context=context)
    df = adapter.compute_indicator(
        df,
        get_indicator("linear_regression_zones", params={"tf1": "D", "tf2": "W"}),
        context=context,
    )
    df = adapter.compute_indicator(df, get_indicator("general_parameters"), context=context)
    df = adapter.compute_indicator(df, get_indicator("volume_algo_profile"), context=context)
    return df


def compute_hazeai_indicator_subset(df: DataFrame, *, context: Dict[str, Any]) -> DataFrame:
    adapter = IndicatorAdapter()

    df = adapter.compute_indicator(df, get_indicator("ai_supertrend"), context=context)
    df = adapter.compute_indicator(df, get_indicator("dynamic_macd_ha"), context=context)
    df = adapter.compute_indicator(df, get_indicator("market_structure_fvg"), context=context)
    df = adapter.compute_indicator(df, get_indicator("pd_array_breaker"), context=context)
    df = adapter.compute_indicator(df, get_indicator("atr2_signals"), context=context)
    df = adapter.compute_indicator(df, get_indicator("pivot_signals"), context=context)
    return df


def compute_hazeai_features(
    df: DataFrame,
    *,
    context: Dict[str, Any],
    fee_bps: float,
    mark_df: DataFrame | None = None,
    funding_df: DataFrame | None = None,
) -> DataFrame:
    df = ensure_timestamp_column(df)
    df = merge_mark_funding_features(
        df,
        mark_df=mark_df,
        funding_df=funding_df,
        fill_missing=True,
    )
    df = compute_baseline_features(df, fee_bps=fee_bps)
    df = compute_hazeai_indicator_subset(df, context=context)
    df = add_distance_features(df)
    return df


def add_hazeai_timeframe_features(
    df: DataFrame,
    *,
    base_timeframe: str,
    timeframes: tuple[str, ...],
    mtf_frames: Dict[str, DataFrame] | None = None,
    fee_bps: float,
) -> DataFrame:
    base_df = ensure_timestamp_column(df.copy())
    base_minutes = timeframe_to_minutes(base_timeframe)

    base_context = {_PY_SFG_TF_CONTEXT_KEY: base_timeframe}
    if any(col not in base_df.columns for col in HAZEAI_FEATURES):
        base_df = compute_hazeai_features(base_df, context=base_context, fee_bps=fee_bps)

    for tf in timeframes:
        prefix = f"tf_{tf}_"
        if tf == base_timeframe:
            for feature in HAZEAI_FEATURES:
                if feature in base_df.columns:
                    base_df[f"{prefix}{feature}"] = base_df[feature]
            continue

        source_df = mtf_frames.get(tf) if mtf_frames else None
        tf_minutes = timeframe_to_minutes(tf)

        if source_df is None or source_df.empty:
            if tf_minutes and base_minutes and tf_minutes < base_minutes:
                source_df = mtf_frames.get("1m") if mtf_frames else None
                if source_df is None or source_df.empty:
                    continue
                if tf != "1m":
                    source_df = resample_ohlcv(source_df, tf)
            else:
                source_df = resample_ohlcv(base_df, tf)

        tf_context = {_PY_SFG_TF_CONTEXT_KEY: tf}
        tf_df = compute_hazeai_features(source_df, context=tf_context, fee_bps=fee_bps)

        for feature in HAZEAI_FEATURES:
            if feature not in tf_df.columns:
                continue
            aligned = align_series_to_timeframe(
                tf_df,
                base_df,
                normalize_timeframe(tf),
                normalize_timeframe(base_timeframe),
                tf_df[feature],
            )
            base_df[f"{prefix}{feature}"] = aligned

    return base_df

def add_mid_tf_features(
    df: DataFrame,
    *,
    base_timeframe: str,
    mid_timeframe: str,
) -> DataFrame:
    df = df.copy()
    base_df = ensure_timestamp_column(df)
    mid_df = resample_ohlcv(base_df, mid_timeframe)

    adapter = IndicatorAdapter()
    mid_ctx = {_PY_SFG_TF_CONTEXT_KEY: mid_timeframe}

    mid_df = adapter.compute_indicator(mid_df, get_indicator("ai_supertrend"), context=mid_ctx)
    mid_df = adapter.compute_indicator(mid_df, get_indicator("dynamic_macd_ha"), context=mid_ctx)

    cols = [
        "ai_st_direction",
        "ai_st_knn_prediction",
        "ai_st_atr",
        "ai_st_supertrend",
        "ai_st_trend_up",
        "ai_st_trend_down",
        "macd_hist",
        "macd_zero_cross_up",
        "macd_zero_cross_down",
        "macd_hist_turn_up",
        "macd_hist_turn_down",
    ]

    for col in cols:
        if col not in mid_df.columns:
            continue
        aligned = align_series_to_timeframe(
            mid_df,
            base_df,
            normalize_timeframe(mid_timeframe),
            normalize_timeframe(base_timeframe),
            mid_df[col],
        )
        df[f"tf_{mid_timeframe}_{col}"] = aligned

    return df


def add_top_tf_market_structure_features(
    df: DataFrame,
    *,
    base_timeframe: str,
    top_timeframe: str,
) -> DataFrame:
    df = df.copy()
    base_df = ensure_timestamp_column(df)
    top_df = resample_ohlcv(base_df, top_timeframe)

    adapter = IndicatorAdapter()
    top_ctx = {_PY_SFG_TF_CONTEXT_KEY: top_timeframe}
    top_df = adapter.compute_indicator(
        top_df, get_indicator("market_structure_fvg", params={"swing_length": 10}), context=top_ctx
    )

    cols = [
        "ms_bos",
        "ms_choch",
        "ms_fvg_bullish",
        "ms_fvg_bearish",
        "ms_active_fvg_count",
    ]

    for col in cols:
        if col not in top_df.columns:
            continue
        aligned = align_series_to_timeframe(
            top_df,
            base_df,
            normalize_timeframe(top_timeframe),
            normalize_timeframe(base_timeframe),
            top_df[col],
        )
        df[f"tf_{top_timeframe}_{col}"] = aligned

    return df


def add_distance_features(df: DataFrame) -> DataFrame:
    df = df.copy()

    if "ai_st_supertrend" in df.columns:
        df["ai_st_dist"] = (df["close"] - df["ai_st_supertrend"]) / df["close"].replace(0, np.nan)

    if "pd_premium_top" in df.columns:
        pd_premium = df["pd_premium_top"].astype("float64")
        df["pd_premium_dist"] = ((pd_premium - df["close"]) / df["close"].replace(0, np.nan)).where(
            pd_premium.notna(), 0.0
        )
    if "pd_equilibrium" in df.columns:
        pd_eq = df["pd_equilibrium"].astype("float64")
        df["pd_equilibrium_dist"] = ((pd_eq - df["close"]) / df["close"].replace(0, np.nan)).where(
            pd_eq.notna(), 0.0
        )
    if "pd_discount_bottom" in df.columns:
        pd_discount = df["pd_discount_bottom"].astype("float64")
        df["pd_discount_dist"] = ((pd_discount - df["close"]) / df["close"].replace(0, np.nan)).where(
            pd_discount.notna(), 0.0
        )

    if "atr2_stop_loss" in df.columns:
        compute_distance_feature(df, level_col="atr2_stop_loss", output_col="atr2_stop_dist")
    if "atr2_take_profit" in df.columns:
        compute_distance_feature(df, level_col="atr2_take_profit", output_col="atr2_tp_dist")

    if "pivot_entry" in df.columns:
        compute_distance_feature(df, level_col="pivot_entry", output_col="pivot_entry_dist")
    if "pivot_sl1" in df.columns:
        compute_distance_feature(df, level_col="pivot_sl1", output_col="pivot_sl1_dist")

    if "gp_allowed_bid_price" in df.columns:
        df["gp_allowed_bid_dist"] = (df["close"] - df["gp_allowed_bid_price"]) / df["close"].replace(
            0, np.nan
        )
    if "gp_allowed_ask_price" in df.columns:
        df["gp_allowed_ask_dist"] = (df["gp_allowed_ask_price"] - df["close"]) / df["close"].replace(
            0, np.nan
        )
    if "gp_long_entry" in df.columns:
        df["gp_long_entry_dist"] = (df["close"] - df["gp_long_entry"]) / df["close"].replace(0, np.nan)
    if "gp_short_entry" in df.columns:
        df["gp_short_entry_dist"] = (df["gp_short_entry"] - df["close"]) / df["close"].replace(
            0, np.nan
        )

    for mid_tf in _MANUAL_MID_TFS:
        supertrend_col = f"tf_{mid_tf}_ai_st_supertrend"
        if supertrend_col in df.columns:
            df[f"tf_{mid_tf}_ai_st_dist"] = (df["close"] - df[supertrend_col]) / df[
                "close"
            ].replace(0, np.nan)

    return df


def add_manual_mtf_features(df: DataFrame, *, base_timeframe: str) -> DataFrame:
    df = df.copy()
    for mid_tf in _MANUAL_MID_TFS:
        df = add_mid_tf_features(df, base_timeframe=base_timeframe, mid_timeframe=mid_tf)
    df = add_top_tf_market_structure_features(
        df, base_timeframe=base_timeframe, top_timeframe=_MANUAL_TOP_TF
    )
    return df


def hazeai_output_columns(horizon: str, *, prefix: str = "hazeai") -> dict[str, str]:
    return {
        "bear": f"{prefix}_dir_{horizon}_bear",
        "neutral": f"{prefix}_dir_{horizon}_neutral",
        "bull": f"{prefix}_dir_{horizon}_bull",
        "ret": f"{prefix}_ret_{horizon}",
    }


__all__ = [
    "build_mtf_context",
    "compute_baseline_features",
    "compute_distance_feature",
    "compute_manual_indicator_suite",
    "add_distance_features",
    "add_manual_mtf_features",
    "merge_mark_funding_features",
    "merge_asof_feature",
    "ensure_timestamp_column",
    "HAZEAI_TIMEFRAMES",
    "HAZEAI_HORIZONS",
    "HAZEAI_DIR_LABELS",
    "HAZEAI_FEATURES",
    "compute_hazeai_features",
    "compute_hazeai_indicator_subset",
    "add_hazeai_timeframe_features",
    "hazeai_output_columns",
]
