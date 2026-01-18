"""
Local dataset builder for Haze ML training.

This module builds supervised datasets from locally cached Freqtrade candle data:
    user_data/data/<exchange>/futures/<pair>-<timeframe>-futures.feather

It computes pySFG indicators (core alpha) via the Haze IndicatorAdapter and derives
additional baseline features (pricing / cost / volatility / liquidity / regime / funding).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.data.history.history_utils import load_pair_history
from freqtrade.enums import CandleType
from freqtrade.exchange.exchange_utils_timeframe import (
    timeframe_to_minutes,
    timeframe_to_resample_freq,
)

from haze.indicators.adapter import IndicatorAdapter
from haze.indicators.registry import get_indicator
from haze.indicators.ml_features import (
    HAZEAI_FEATURES,
    HAZEAI_TIMEFRAMES,
    add_hazeai_timeframe_features,
    compute_hazeai_features,
)

from sfg_auto_trading.data.timeframe import align_series_to_timeframe, normalize_timeframe

_PY_SFG_MTF_CONTEXT_KEY = "mtf"
_PY_SFG_TF_CONTEXT_KEY = "timeframe"

_MANUAL_MID_TFS: tuple[str, ...] = ("1h", "4h")
_MANUAL_TOP_TF: str = "1d"
_MANUAL_TOP_TF2: str = "1w"
_MANUAL_1M_TF: str = "1m"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SupervisedDataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    label_name: str
    timeframe: str
    horizon_candles: int
    pairs: list[str]
    row_pairs: np.ndarray
    row_dates: np.ndarray
    direction_threshold: float | None = None


def _ensure_utc(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True)


def _ensure_timestamp_column(df: DataFrame) -> DataFrame:
    """
    Ensure df has a timezone-aware UTC `timestamp` column required by pySFG.

    Freqtrade history data uses `date` as the candle open time. pySFG expects
    a `timestamp` column containing the same open time (UTC).
    """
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


def _parse_horizon_candles(label: str, timeframe: str) -> int:
    """
    Parse horizon from label name.

    Supported patterns:
      - future_return_<N>c  (candles)
      - future_return_<N>m  (minutes)
      - future_return_<N>h  (hours)
      - future_return_<N>d  (days)
      - future_direction_*  (same rules)

    Defaults to 1 candle if parsing fails.
    """
    parts = label.split("_")
    if len(parts) < 3:
        return 1

    horizon = parts[-1]
    if horizon.endswith("c") and horizon[:-1].isdigit():
        return int(horizon[:-1])

    if horizon[:-1].isdigit() and horizon[-1] in {"m", "h", "d"}:
        value = int(horizon[:-1])
        unit = horizon[-1]
        minutes = value if unit == "m" else value * 60 if unit == "h" else value * 60 * 24
        tf_minutes = timeframe_to_minutes(timeframe)
        if tf_minutes <= 0:
            return 1
        return max(1, minutes // tf_minutes)

    return 1


def _merge_asof_feature(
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


def _resample_ohlcv(df: DataFrame, target_timeframe: str) -> DataFrame:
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
    return _ensure_timestamp_column(ohlcv)


def _load_local_ohlcv(
    *,
    pair: str,
    timeframe: str,
    datadir: Path,
    candle_type: CandleType,
) -> DataFrame:
    df = load_pair_history(pair=pair, timeframe=timeframe, datadir=datadir, candle_type=candle_type)
    if df.empty:
        raise FileNotFoundError(
            f"No local OHLCV data found for {pair} ({timeframe}, {candle_type}). "
            f"Expected under: {datadir}"
        )

    df = df.copy()
    df["date"] = _ensure_utc(df["date"])
    return _ensure_timestamp_column(df)


def _compute_baseline_features(
    df: DataFrame,
    *,
    fee_bps: float,
) -> DataFrame:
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

    # Regime proxy: trend strength = (EMA_fast - EMA_slow) / close
    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=60, adjust=False).mean()
    df["trend_strength"] = (ema_fast - ema_slow) / close.replace(0, np.nan)

    # Simple regime id: 0 ranging, 1 uptrend, 2 downtrend, 3 high-vol
    trend_threshold = 0.0015
    high_vol_threshold = df["vol_48"].rolling(window=96, min_periods=96).median() * 1.5
    df["regime_id"] = 0
    df.loc[df["trend_strength"] > trend_threshold, "regime_id"] = 1
    df.loc[df["trend_strength"] < -trend_threshold, "regime_id"] = 2
    df.loc[df["vol_48"] > high_vol_threshold, "regime_id"] = 3

    # Baseline transaction cost proxy (bps): fee + spread_proxy + impact_proxy
    # Spread proxy uses intrabar range; impact proxy uses volatility and inverse liquidity.
    spread_proxy_bps = df["atr_pct"].clip(lower=0) * 10_000.0 * 0.25
    liquidity_proxy = df["volume_ma_48"].clip(lower=1.0)
    impact_proxy_bps = (df["vol_48"].clip(lower=0) * 10_000.0) / np.sqrt(liquidity_proxy)
    df["cost_bps"] = float(fee_bps) + spread_proxy_bps + impact_proxy_bps

    # Liquidity score (higher is better)
    df["liq_score"] = np.log1p(df["volume_ma_48"].clip(lower=0))

    typical_price = (high + low + close) / 3.0
    vwap_num = (typical_price * volume).rolling(window=48, min_periods=48).sum()
    vwap_den = volume.rolling(window=48, min_periods=48).sum().replace(0, np.nan)
    df["vwap_48"] = vwap_num / vwap_den
    df["price_vs_vwap_48"] = (close - df["vwap_48"]) / close.replace(0, np.nan)

    return df


def _compute_distance_feature(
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


def _compute_cross_asset_features(
    df_all: DataFrame,
    *,
    pairs: list[str],
) -> DataFrame:
    """
    Compute cross-asset features for multi-asset learning.

    Adds 10 cross-asset features that capture market-wide dynamics:
    1. btc_dominance: BTC market cap dominance proxy
    2. eth_btc_ratio: ETH/BTC price ratio
    3. eth_btc_momentum: 1h momentum of ETH/BTC ratio
    4. sol_btc_ratio: SOL/BTC price ratio
    5. sol_btc_momentum: 1h momentum of SOL/BTC ratio
    6. btc_eth_correlation: 4h rolling correlation of returns
    7. market_volume_surge: Total volume vs 4h MA
    8. market_regime: BTC trend regime (based on 200 EMA)
    9. vol_regime: Volatility regime (low/medium/high)
    10. asset_* (one-hot): Asset identification

    Args:
        df_all: Combined dataframe with all pairs (sorted by pair, date)
        pairs: List of pair strings

    Returns:
        df_all with cross-asset feature columns added
    """
    # Identify which pairs are present
    btc_pair = None
    eth_pair = None
    sol_pair = None

    for pair in pairs:
        pair_upper = pair.upper()
        if "BTC" in pair_upper and "USDT" in pair_upper:
            btc_pair = pair
        elif "ETH" in pair_upper and "USDT" in pair_upper:
            eth_pair = pair
        elif "SOL" in pair_upper and "USDT" in pair_upper:
            sol_pair = pair

    # Extract per-asset dataframes aligned by date
    asset_data = {}
    for pair_name, pair_str in [("BTC", btc_pair), ("ETH", eth_pair), ("SOL", sol_pair)]:
        if pair_str is not None:
            pair_df = df_all[df_all["pair"] == pair_str].copy()
            pair_df = pair_df.set_index("date")
            asset_data[pair_name] = pair_df

    # Create a unified date index from all available pairs
    all_dates = pd.concat([df["close"] for df in asset_data.values()], axis=0).index.unique()
    all_dates = pd.DatetimeIndex(sorted(all_dates))

    # Reindex all asset data to common date index
    for asset in asset_data:
        asset_data[asset] = asset_data[asset].reindex(all_dates)

    # ========== Feature 1-5: Price Ratios and Momentum ==========

    # BTC dominance proxy: BTC_price / (BTC + ETH + SOL prices)
    if "BTC" in asset_data and "ETH" in asset_data and "SOL" in asset_data:
        btc_close = asset_data["BTC"]["close"]
        eth_close = asset_data["ETH"]["close"]
        sol_close = asset_data["SOL"]["close"]
        total_price = btc_close + eth_close + sol_close
        btc_dominance = btc_close / total_price.replace(0, np.nan)
    elif "BTC" in asset_data:
        btc_dominance = pd.Series(1.0, index=all_dates)
    else:
        btc_dominance = pd.Series(np.nan, index=all_dates)

    # ETH/BTC ratio and momentum (12 periods = 1h for 5m timeframe)
    if "ETH" in asset_data and "BTC" in asset_data:
        eth_btc_ratio = asset_data["ETH"]["close"] / asset_data["BTC"]["close"].replace(0, np.nan)
        eth_btc_momentum = eth_btc_ratio.pct_change(12)
    else:
        eth_btc_ratio = pd.Series(np.nan, index=all_dates)
        eth_btc_momentum = pd.Series(np.nan, index=all_dates)

    # SOL/BTC ratio and momentum
    if "SOL" in asset_data and "BTC" in asset_data:
        sol_btc_ratio = asset_data["SOL"]["close"] / asset_data["BTC"]["close"].replace(0, np.nan)
        sol_btc_momentum = sol_btc_ratio.pct_change(12)
    else:
        sol_btc_ratio = pd.Series(np.nan, index=all_dates)
        sol_btc_momentum = pd.Series(np.nan, index=all_dates)

    # ========== Feature 6: BTC-ETH Correlation ==========

    # 4h rolling correlation (48 periods for 5m timeframe)
    if "BTC" in asset_data and "ETH" in asset_data:
        btc_ret = asset_data["BTC"]["close"].pct_change()
        eth_ret = asset_data["ETH"]["close"].pct_change()
        btc_eth_corr = btc_ret.rolling(window=48, min_periods=24).corr(eth_ret)
    else:
        btc_eth_corr = pd.Series(np.nan, index=all_dates)

    # ========== Feature 7: Market Volume Surge ==========

    # Total market volume vs 4h MA (48 periods)
    total_volume = pd.Series(0.0, index=all_dates)
    for asset in asset_data.values():
        total_volume = total_volume.add(asset["volume"].fillna(0), fill_value=0)

    volume_ma_48 = total_volume.rolling(window=48, min_periods=48).mean()
    market_volume_surge = total_volume / volume_ma_48.replace(0, np.nan)

    # ========== Feature 8: Market Regime (BTC trend) ==========

    # Market regime based on BTC 200-period EMA slope
    if "BTC" in asset_data:
        btc_close = asset_data["BTC"]["close"]
        btc_ema_200 = btc_close.ewm(span=200, adjust=False).mean()
        ema_diff_20 = btc_ema_200.diff(20)  # 20-period change in EMA
        market_regime = np.sign(ema_diff_20)  # 1=uptrend, 0=flat, -1=downtrend
    else:
        market_regime = pd.Series(0, index=all_dates)

    # ========== Feature 9: Volatility Regime ==========

    # Average volatility across all assets
    vol_list = []
    for asset in asset_data.values():
        if "vol_48" in asset.columns:
            vol_list.append(asset["vol_48"])
        else:
            # Compute on-the-fly if not present
            ret = asset["close"].pct_change()
            vol = ret.rolling(window=48, min_periods=48).std()
            vol_list.append(vol)

    if vol_list:
        avg_vol = pd.concat(vol_list, axis=1).mean(axis=1)
        # Categorize into 3 regimes: 0=low, 1=medium, 2=high
        vol_regime = pd.cut(avg_vol, bins=3, labels=[0, 1, 2]).astype(float)
    else:
        vol_regime = pd.Series(1, index=all_dates)  # Default to medium

    # ========== Feature 10: Asset One-Hot Encoding ==========
    # This will be added directly to df_all for each row based on pair

    # Now merge these features back to df_all
    cross_features = pd.DataFrame({
        "btc_dominance": btc_dominance,
        "eth_btc_ratio": eth_btc_ratio,
        "eth_btc_momentum": eth_btc_momentum,
        "sol_btc_ratio": sol_btc_ratio,
        "sol_btc_momentum": sol_btc_momentum,
        "btc_eth_correlation": btc_eth_corr,
        "market_volume_surge": market_volume_surge,
        "market_regime": market_regime,
        "vol_regime": vol_regime,
    }, index=all_dates)

    # Merge back to df_all by date
    df_all = df_all.merge(
        cross_features,
        left_on="date",
        right_index=True,
        how="left",
    )

    # Add asset one-hot encoding
    df_all["asset_BTC"] = (df_all["pair"].str.upper().str.contains("BTC")).astype(int)
    df_all["asset_ETH"] = (df_all["pair"].str.upper().str.contains("ETH") &
                           ~df_all["pair"].str.upper().str.contains("BTC")).astype(int)
    df_all["asset_SOL"] = (df_all["pair"].str.upper().str.contains("SOL")).astype(int)

    return df_all


def _build_mtf_data(
    *,
    base_df: DataFrame,
    base_timeframe: str,
    pair: str,
    datadir: Path,
    candle_type: CandleType,
    require_1m: bool,
) -> dict[str, DataFrame]:
    mtf: dict[str, DataFrame] = {}

    # 1m data (required by GeneralParameters)
    tf_1m_norm = normalize_timeframe(_MANUAL_1M_TF)
    if require_1m:
        one_min = load_pair_history(
            pair=pair,
            timeframe=_MANUAL_1M_TF,
            datadir=datadir,
            candle_type=candle_type,
        )
        if one_min.empty:
            raise FileNotFoundError(
                f"Missing required 1m data for {pair}. "
                "Run `haze download-data` for timeframe 1m (binance futures)."
            )
        one_min = one_min.copy()
        one_min["date"] = _ensure_utc(one_min["date"])
        mtf[tf_1m_norm] = _ensure_timestamp_column(one_min)

    # Daily / weekly (used by LinearRegressionZones when configured per manual)
    mtf[normalize_timeframe(_MANUAL_TOP_TF)] = _resample_ohlcv(base_df, _MANUAL_TOP_TF)
    mtf[normalize_timeframe(_MANUAL_TOP_TF2)] = _resample_ohlcv(base_df, _MANUAL_TOP_TF2)

    return mtf


def _add_mid_tf_features(
    df: DataFrame,
    *,
    base_timeframe: str,
    mid_timeframe: str,
) -> DataFrame:
    """
    Manual mid-layer confirmation features (SFG_Indicators_Manual.md).

    - Resample base candles to mid timeframe (1h/4h)
    - Compute AI SuperTrend + Dynamic MACD HA on mid timeframe
    - Align a subset of columns back to base timeframe using close-time alignment
    """
    df = df.copy()
    base_df = _ensure_timestamp_column(df)
    mid_df = _resample_ohlcv(base_df, mid_timeframe)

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


def _add_top_tf_market_structure_features(
    df: DataFrame,
    *,
    base_timeframe: str,
    top_timeframe: str,
) -> DataFrame:
    """
    Manual top-layer context features (SFG_Indicators_Manual.md).

    Compute MarketStructureFVG on a higher timeframe (default 1d) and align back.
    """
    df = df.copy()
    base_df = _ensure_timestamp_column(df)
    top_df = _resample_ohlcv(base_df, top_timeframe)

    adapter = IndicatorAdapter()
    top_ctx = {_PY_SFG_TF_CONTEXT_KEY: top_timeframe}
    # Daily context often has fewer samples in local caches; reduce swing_length so min_bars fits.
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


def _build_pair_dataframe(
    *,
    pair: str,
    timeframe: str,
    datadir: Path,
    candle_type: CandleType,
    include_mark: bool,
    include_funding: bool,
    mark_timeframe: str,
    funding_timeframe: str,
    fee_bps: float,
) -> DataFrame:
    df = _load_local_ohlcv(pair=pair, timeframe=timeframe, datadir=datadir, candle_type=candle_type)

    mtf_data = _build_mtf_data(
        base_df=df,
        base_timeframe=timeframe,
        pair=pair,
        datadir=datadir,
        candle_type=candle_type,
        require_1m=True,
    )

    # Compute all SFG indicators (aligned with pySFG/sfg/SFG_Indicators_Manual.md).
    adapter = IndicatorAdapter()
    ctx = {
        _PY_SFG_TF_CONTEXT_KEY: timeframe,
        _PY_SFG_MTF_CONTEXT_KEY: mtf_data,
    }

    df = adapter.compute_indicator(df, get_indicator("ai_supertrend"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("atr2_signals"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("pivot_signals"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("ai_momentum_index"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("dynamic_macd_ha"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("market_structure_fvg"), context=ctx)
    df = adapter.compute_indicator(df, get_indicator("pd_array_breaker"), context=ctx)
    df = adapter.compute_indicator(
        df,
        get_indicator("linear_regression_zones", params={"tf1": "D", "tf2": "W"}),
        context=ctx,
    )
    df = adapter.compute_indicator(df, get_indicator("general_parameters"), context=ctx)
    # Volume Algo Profile only writes the latest POC value (sparse). Kept for completeness.
    df = adapter.compute_indicator(df, get_indicator("volume_algo_profile"), context=ctx)

    # Manual multi-timeframe guidance: mid (1h/4h) + top (1d) context.
    for mid_tf in _MANUAL_MID_TFS:
        df = _add_mid_tf_features(df, base_timeframe=timeframe, mid_timeframe=mid_tf)
    df = _add_top_tf_market_structure_features(df, base_timeframe=timeframe, top_timeframe=_MANUAL_TOP_TF)

    # Merge mark price (pricing model input) and compute basis.
    if include_mark:
        mark_df = load_pair_history(
            pair=pair,
            timeframe=mark_timeframe,
            datadir=datadir,
            candle_type=CandleType.MARK,
            fill_up_missing=False,
        )
        if not mark_df.empty:
            # Use mark "open" as the safest non-leaky proxy at this sampling frequency.
            df = _merge_asof_feature(df, mark_df, value_column="open", output_column="mark_price")
            df["basis"] = (df["mark_price"] - df["close"]) / df["close"].replace(0, np.nan)
            df["fair_price"] = df["mark_price"]
        else:
            df["mark_price"] = np.nan
            df["basis"] = np.nan
            df["fair_price"] = df["close"]
    else:
        df["fair_price"] = df["close"]

    # Merge funding rate (carry model input).
    if include_funding:
        funding_df = load_pair_history(
            pair=pair,
            timeframe=funding_timeframe,
            datadir=datadir,
            candle_type=CandleType.FUNDING_RATE,
            fill_up_missing=False,
        )
        if not funding_df.empty:
            # Funding rates are stored in "open" by Freqtrade downloader.
            df = _merge_asof_feature(df, funding_df, value_column="open", output_column="funding_rate")
        else:
            df["funding_rate"] = 0.0
    else:
        df["funding_rate"] = 0.0

    df = _compute_baseline_features(df, fee_bps=fee_bps)

    # Derived distance features for sparse price-level outputs (avoid dropping most rows).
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
        _compute_distance_feature(df, level_col="atr2_stop_loss", output_col="atr2_stop_dist")
    if "atr2_take_profit" in df.columns:
        _compute_distance_feature(df, level_col="atr2_take_profit", output_col="atr2_tp_dist")

    if "pivot_entry" in df.columns:
        _compute_distance_feature(df, level_col="pivot_entry", output_col="pivot_entry_dist")
    if "pivot_sl1" in df.columns:
        _compute_distance_feature(df, level_col="pivot_sl1", output_col="pivot_sl1_dist")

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
        df["gp_short_entry_dist"] = (df["gp_short_entry"] - df["close"]) / df["close"].replace(0, np.nan)

    for mid_tf in _MANUAL_MID_TFS:
        supertrend_col = f"tf_{mid_tf}_ai_st_supertrend"
        if supertrend_col in df.columns:
            df[f"tf_{mid_tf}_ai_st_dist"] = (df["close"] - df[supertrend_col]) / df["close"].replace(
                0, np.nan
            )

    df["pair"] = pair
    return df


def build_supervised_dataset(
    *,
    pairs: list[str],
    timeframe: str,
    datadir: Path,
    candle_type: CandleType = CandleType.FUTURES,
    label: str = "future_return_3h",
    features: list[str] | None = None,
    include_mark: bool = True,
    include_funding: bool = True,
    mark_timeframe: str = "1h",
    funding_timeframe: str = "1h",
    fee_bps: float = 4.0,
    direction_threshold: float = 0.0,
) -> SupervisedDataset:
    """
    Build a supervised dataset from local data.

    Args:
        pairs: Freqtrade pair strings, e.g. ["BTC/USDT:USDT"]
        timeframe: Base timeframe, e.g. "5m"
        datadir: Exchange datadir, e.g. user_data/data/binance
        candle_type: Futures by default
        label: Target label name (also encodes horizon)
        features: Feature columns to select (None uses a reasonable default set)
        include_mark: Merge mark price candles and add basis/fair_price
        include_funding: Merge funding rates and add funding_rate
        fee_bps: Fee in bps used by baseline cost model
        direction_threshold: Min abs return for direction labels (<= threshold is ignored)
    """
    if not pairs:
        raise ValueError("pairs must not be empty.")
    if not datadir.exists():
        raise FileNotFoundError(f"datadir does not exist: {datadir}")

    horizon_candles = _parse_horizon_candles(label, timeframe=timeframe)

    per_pair_frames: list[DataFrame] = []
    for pair in pairs:
        per_pair_frames.append(
            _build_pair_dataframe(
                pair=pair,
                timeframe=timeframe,
                datadir=datadir,
                candle_type=candle_type,
                include_mark=include_mark,
                include_funding=include_funding,
                mark_timeframe=mark_timeframe,
                funding_timeframe=funding_timeframe,
                fee_bps=fee_bps,
            )
        )

    df_all = pd.concat(per_pair_frames, ignore_index=True)
    df_all = df_all.sort_values(["pair", "date"]).reset_index(drop=True)

    # Labels
    if label.startswith("future_return"):
        df_all[label] = (
            df_all.groupby("pair")["close"].shift(-horizon_candles) / df_all["close"] - 1.0
        )
    elif label.startswith("future_direction"):
        future_ret = (
            df_all.groupby("pair")["close"].shift(-horizon_candles) / df_all["close"] - 1.0
        )
        threshold = float(direction_threshold or 0.0)
        if threshold > 0:
            direction = np.where(future_ret > 0, 1, 0).astype("int64")
            df_all[label] = np.where(future_ret.abs() > threshold, direction, np.nan)
        else:
            df_all[label] = np.where(future_ret.notna(), (future_ret > 0).astype("int64"), np.nan)
    else:
        raise ValueError(f"Unsupported label: {label}")

    # Default feature set (numeric-first; core pySFG + baseline models).
    if features is None:
        features = [
            # Baseline (cost/vol/liq/regime)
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
            # AI SuperTrend (entry / trend)
            "ai_st_direction",
            "ai_st_knn_prediction",
            "ai_st_atr",
            "ai_st_dist",
            "ai_st_start_trend_up",
            "ai_st_start_trend_down",
            "ai_st_trend_up",
            "ai_st_trend_down",
            # Dynamic MACD HA (trend confirmation)
            "macd_hist",
            "macd_zero_cross_up",
            "macd_zero_cross_down",
            "macd_hist_turn_up",
            "macd_hist_turn_down",
            "macd_bullish_reversal",
            "macd_bearish_reversal",
            # Market Structure + FVG (structure context)
            "ms_bos",
            "ms_choch",
            "ms_fvg_bullish",
            "ms_fvg_bearish",
            "ms_active_fvg_count",
            # PD Array + Breaker (breakout / RR)
            "pd_bb_dir",
            "pd_sign_up",
            "pd_sign_dn",
            "pd_cancel_up",
            "pd_cancel_dn",
            "pd_bullish_breaker",
            "pd_bearish_breaker",
            "pd_premium_dist",
            "pd_equilibrium_dist",
            "pd_discount_dist",
            # ATR2 (volatility / reversal)
            "atr2_confirmation",
            "atr2_confirmation_ma",
            "atr2_mlmi",
            "atr2_mlmi_ma",
            "atr2_buy_signal",
            "atr2_sell_signal",
            "atr2_up_trend",
            "atr2_down_trend",
            "atr2_volume_increase",
            "atr2_stop_dist",
            "atr2_tp_dist",
            # Pivot signals (support/resistance entries + trailing behavior)
            "pivot_buy_signal",
            "pivot_sell_signal",
            "pivot_nearsup",
            "pivot_nearres",
            "pivot_longtrade",
            "pivot_shorttrade",
            "pivot_entry_dist",
            "pivot_sl1_dist",
            # AI Momentum Index (mean reversion / momentum)
            "ai_mom_knn",
            "ai_mom_ma",
            "ai_mom_overbought",
            "ai_mom_oversold",
            "ai_mom_buy_signal",
            "ai_mom_sell_signal",
            "ai_mom_p_mid_over",
            "ai_mom_p_mid_under",
            "ai_mom_p_ma_over",
            "ai_mom_p_ma_under",
            # Linear regression zones (higher-tf zones via mtf context)
            "linreg_slope",
            "linreg_supply_zone",
            "linreg_demand_zone",
            # General parameters (grid / allowed prices via 1m mtf context)
            "gp_in_wiggle_zone",
            "gp_allowed_bid_dist",
            "gp_allowed_ask_dist",
            "gp_long_entry_dist",
            "gp_short_entry_dist",
            # Manual timeframe hierarchy: 1h/4h confirmation + 1d structure
            "tf_1h_ai_st_direction",
            "tf_1h_ai_st_dist",
            "tf_1h_macd_hist",
            "tf_4h_ai_st_direction",
            "tf_4h_ai_st_dist",
            "tf_4h_macd_hist",
            "tf_1d_ms_bos",
            "tf_1d_ms_choch",
            "tf_1d_ms_fvg_bullish",
            "tf_1d_ms_fvg_bearish",
            "tf_1d_ms_active_fvg_count",
        ]

    missing = [col for col in features if col not in df_all.columns]
    if missing:
        raise ValueError(f"Requested features not found: {missing}")

    feature_df = df_all[features].copy()

    # Some higher-timeframe context features may be unavailable early in the dataset due to
    # indicator warmup (e.g., daily MarketStructureFVG). Fill them to avoid collapsing
    # the usable sample size while keeping later values intact.
    fill_zero_cols = [
        "tf_1d_ms_bos",
        "tf_1d_ms_choch",
        "tf_1d_ms_fvg_bullish",
        "tf_1d_ms_fvg_bearish",
        "tf_1d_ms_active_fvg_count",
    ]
    for col in fill_zero_cols:
        if col not in feature_df.columns:
            continue
        if feature_df[col].dtype == "bool":
            feature_df[col] = feature_df[col].fillna(False)
        else:
            feature_df[col] = feature_df[col].fillna(0.0)
    # Convert bool to int for MLX.
    for col in feature_df.columns:
        if feature_df[col].dtype == "bool":
            feature_df[col] = feature_df[col].astype("int64")
        elif feature_df[col].dtype == "object":
            feature_df[col] = pd.factorize(feature_df[col])[0].astype("int64")

    # Drop rows with NaNs (startup and label tail).
    valid = feature_df.notna().all(axis=1) & df_all[label].notna()
    feature_df = feature_df.loc[valid]
    target = df_all.loc[valid, label]

    X = feature_df.to_numpy(dtype=np.float32)
    y = target.to_numpy(dtype=np.float32)
    row_pairs = df_all.loc[valid, "pair"].to_numpy()
    row_dates = df_all.loc[valid, "date"].to_numpy()

    return SupervisedDataset(
        X=X,
        y=y,
        feature_names=list(feature_df.columns),
        label_name=label,
        timeframe=timeframe,
        horizon_candles=horizon_candles,
        pairs=list(pairs),
        row_pairs=row_pairs,
        row_dates=row_dates,
        direction_threshold=direction_threshold if label.startswith("future_direction") else None,
    )


@dataclass(frozen=True)
class MultiHeadDataset:
    """
    Supervised dataset with dual labels for multi-head training.

    Extends SupervisedDataset to support:
    - Direction prediction (3-class classification)
    - Return prediction (regression)
    """

    X: np.ndarray
    y_direction: np.ndarray  # int64 labels: 0=bearish, 1=neutral, 2=bullish
    y_return: np.ndarray  # float32 continuous returns
    feature_names: list[str]
    direction_label: str
    return_label: str
    timeframe: str
    horizon_candles: int
    pairs: list[str]
    row_pairs: np.ndarray
    row_dates: np.ndarray
    direction_threshold: float


@dataclass(frozen=True)
class HazeAIDataset:
    X: np.ndarray  # shape: (N, T, F)
    y_direction: np.ndarray  # shape: (N, H)
    y_return: np.ndarray  # shape: (N, H)
    feature_names: list[str]
    timeframes: list[str]
    horizons: list[str]
    timeframe: str
    horizon_candles: list[int]
    pairs: list[str]
    row_pairs: np.ndarray
    row_dates: np.ndarray
    direction_threshold: float


def build_multihead_dataset(
    *,
    pairs: list[str],
    timeframe: str,
    datadir: Path,
    candle_type: CandleType = CandleType.FUTURES,
    horizon: str = "3h",
    features: list[str] | None = None,
    include_mark: bool = True,
    include_funding: bool = True,
    mark_timeframe: str = "1h",
    funding_timeframe: str = "1h",
    fee_bps: float = 4.0,
    direction_threshold: float = 0.002,
) -> MultiHeadDataset:
    """
    Build a multi-head dataset with direction + return labels.

    Args:
        pairs: Freqtrade pair strings, e.g. ["BTC/USDT:USDT", "ETH/USDT:USDT"]
        timeframe: Base timeframe, e.g. "5m"
        datadir: Exchange datadir, e.g. user_data/data/binance
        candle_type: Futures by default
        horizon: Prediction horizon (e.g., "3h", "36c", "30m")
        features: Feature columns to select (None uses default set)
        include_mark: Merge mark price candles
        include_funding: Merge funding rates
        fee_bps: Fee in bps for cost model
        direction_threshold: Min abs return for direction labels (default: 0.002 = 0.2%)

    Returns:
        MultiHeadDataset with y_direction (int64) and y_return (float32)
    """
    if not pairs:
        raise ValueError("pairs must not be empty.")
    if not datadir.exists():
        raise FileNotFoundError(f"datadir does not exist: {datadir}")

    # Parse horizon to candles
    horizon_candles = _parse_horizon_candles(f"future_return_{horizon}", timeframe=timeframe)

    # Build per-pair dataframes (same as build_supervised_dataset)
    per_pair_frames: list[DataFrame] = []
    for pair in pairs:
        per_pair_frames.append(
            _build_pair_dataframe(
                pair=pair,
                timeframe=timeframe,
                datadir=datadir,
                candle_type=candle_type,
                include_mark=include_mark,
                include_funding=include_funding,
                mark_timeframe=mark_timeframe,
                funding_timeframe=funding_timeframe,
                fee_bps=fee_bps,
            )
        )

    df_all = pd.concat(per_pair_frames, ignore_index=True)
    df_all = df_all.sort_values(["pair", "date"]).reset_index(drop=True)

    # ==================== Cross-Asset Features ====================

    # Compute cross-asset features for multi-asset learning
    df_all = _compute_cross_asset_features(df_all, pairs=pairs)

    # ==================== Dual Label Generation ====================

    # Compute future return (continuous)
    future_return = (
        df_all.groupby("pair")["close"].shift(-horizon_candles) / df_all["close"] - 1.0
    )

    # Direction labels (3-class classification):
    # - bearish (0): return < -threshold
    # - neutral (1): -threshold <= return <= threshold
    # - bullish (2): return > threshold
    threshold = float(direction_threshold)
    direction_labels = np.full(len(df_all), -1, dtype=np.int64)  # -1 = invalid

    direction_labels[future_return > threshold] = 2  # bullish
    direction_labels[future_return < -threshold] = 0  # bearish
    direction_labels[
        (future_return >= -threshold) & (future_return <= threshold)
    ] = 1  # neutral

    # Mark invalid rows (no future data or NaN)
    direction_labels[future_return.isna()] = -1

    df_all["future_direction"] = direction_labels
    df_all["future_return"] = future_return

    # ==================== Feature Selection ====================

    if features is None:
        # Use default feature set from build_supervised_dataset
        features = [
            # Baseline (cost/vol/liq/regime)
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
            # AI SuperTrend (entry / trend)
            "ai_st_direction",
            "ai_st_knn_prediction",
            "ai_st_atr",
            "ai_st_dist",
            "ai_st_start_trend_up",
            "ai_st_start_trend_down",
            "ai_st_trend_up",
            "ai_st_trend_down",
            # Dynamic MACD HA (trend confirmation)
            "macd_hist",
            "macd_zero_cross_up",
            "macd_zero_cross_down",
            "macd_hist_turn_up",
            "macd_hist_turn_down",
            "macd_bullish_reversal",
            "macd_bearish_reversal",
            # Market Structure + FVG (structure context)
            "ms_bos",
            "ms_choch",
            "ms_fvg_bullish",
            "ms_fvg_bearish",
            "ms_active_fvg_count",
            # PD Array + Breaker (breakout / RR)
            "pd_bb_dir",
            "pd_sign_up",
            "pd_sign_dn",
            "pd_cancel_up",
            "pd_cancel_dn",
            "pd_bullish_breaker",
            "pd_bearish_breaker",
            "pd_premium_dist",
            "pd_equilibrium_dist",
            "pd_discount_dist",
            # ATR2 (volatility / reversal)
            "atr2_confirmation",
            "atr2_confirmation_ma",
            "atr2_mlmi",
            "atr2_mlmi_ma",
            "atr2_buy_signal",
            "atr2_sell_signal",
            "atr2_up_trend",
            "atr2_down_trend",
            "atr2_volume_increase",
            "atr2_stop_dist",
            "atr2_tp_dist",
            # Pivot signals
            "pivot_buy_signal",
            "pivot_sell_signal",
            "pivot_nearsup",
            "pivot_nearres",
            "pivot_longtrade",
            "pivot_shorttrade",
            "pivot_entry_dist",
            "pivot_sl1_dist",
            # AI Momentum Index
            "ai_mom_knn",
            "ai_mom_ma",
            "ai_mom_overbought",
            "ai_mom_oversold",
            "ai_mom_buy_signal",
            "ai_mom_sell_signal",
            "ai_mom_p_mid_over",
            "ai_mom_p_mid_under",
            "ai_mom_p_ma_over",
            "ai_mom_p_ma_under",
            # Linear regression zones
            "linreg_slope",
            "linreg_supply_zone",
            "linreg_demand_zone",
            # General parameters
            "gp_in_wiggle_zone",
            "gp_allowed_bid_dist",
            "gp_allowed_ask_dist",
            "gp_long_entry_dist",
            "gp_short_entry_dist",
            # Manual timeframe hierarchy
            "tf_1h_ai_st_direction",
            "tf_1h_ai_st_dist",
            "tf_1h_macd_hist",
            "tf_4h_ai_st_direction",
            "tf_4h_ai_st_dist",
            "tf_4h_macd_hist",
            "tf_1d_ms_bos",
            "tf_1d_ms_choch",
            "tf_1d_ms_fvg_bullish",
            "tf_1d_ms_fvg_bearish",
            "tf_1d_ms_active_fvg_count",
            # Cross-asset features (multi-asset learning)
            "btc_dominance",
            "eth_btc_ratio",
            "eth_btc_momentum",
            "sol_btc_ratio",
            "sol_btc_momentum",
            "btc_eth_correlation",
            "market_volume_surge",
            "market_regime",
            "vol_regime",
            "asset_BTC",
            "asset_ETH",
            "asset_SOL",
        ]

    missing = [col for col in features if col not in df_all.columns]
    if missing:
        raise ValueError(f"Requested features not found: {missing}")

    feature_df = df_all[features].copy()

    # Fill higher-timeframe context features
    fill_zero_cols = [
        "tf_1d_ms_bos",
        "tf_1d_ms_choch",
        "tf_1d_ms_fvg_bullish",
        "tf_1d_ms_fvg_bearish",
        "tf_1d_ms_active_fvg_count",
    ]
    for col in fill_zero_cols:
        if col not in feature_df.columns:
            continue
        if feature_df[col].dtype == "bool":
            feature_df[col] = feature_df[col].fillna(False)
        else:
            feature_df[col] = feature_df[col].fillna(0.0)

    # Convert bool to int for MLX
    for col in feature_df.columns:
        if feature_df[col].dtype == "bool":
            feature_df[col] = feature_df[col].astype("int64")
        elif feature_df[col].dtype == "object":
            feature_df[col] = pd.factorize(feature_df[col])[0].astype("int64")

    # Drop rows with NaNs in features or labels (including neutral class)
    valid = (
        feature_df.notna().all(axis=1)
        & df_all["future_direction"].notna()
        & (df_all["future_direction"] >= 0)  # Valid direction label
        & df_all["future_return"].notna()
    )

    feature_df = feature_df.loc[valid]
    direction_labels = df_all.loc[valid, "future_direction"].to_numpy(dtype=np.int64)
    return_labels = df_all.loc[valid, "future_return"].to_numpy(dtype=np.float32)

    X = feature_df.to_numpy(dtype=np.float32)
    row_pairs = df_all.loc[valid, "pair"].to_numpy()
    row_dates = df_all.loc[valid, "date"].to_numpy()

    return MultiHeadDataset(
        X=X,
        y_direction=direction_labels,
        y_return=return_labels,
        feature_names=list(feature_df.columns),
        direction_label=f"future_direction_{horizon}",
        return_label=f"future_return_{horizon}",
        timeframe=timeframe,
        horizon_candles=horizon_candles,
        pairs=list(pairs),
        row_pairs=row_pairs,
        row_dates=row_dates,
        direction_threshold=direction_threshold,
    )


def build_hazeai_dataset(
    *,
    pairs: list[str],
    timeframe: str,
    datadir: Path,
    candle_type: CandleType = CandleType.FUTURES,
    horizons: list[str] | None = None,
    timeframes: list[str] | None = None,
    include_mark: bool = True,
    include_funding: bool = True,
    mark_timeframe: str = "1h",
    funding_timeframe: str = "1h",
    fee_bps: float = 4.0,
    direction_threshold: float = 0.001,
    min_bars: int = 2000,
) -> HazeAIDataset:
    if not pairs:
        raise ValueError("pairs must not be empty.")
    if not datadir.exists():
        raise FileNotFoundError(f"datadir does not exist: {datadir}")

    horizons = list(horizons or HAZEAI_TIMEFRAMES)
    timeframes = list(timeframes or HAZEAI_TIMEFRAMES)

    logger.info(
        "Building HazeAI dataset: pairs=%s timeframe=%s timeframes=%s horizons=%s",
        pairs,
        timeframe,
        timeframes,
        horizons,
    )

    tf_feature_columns: dict[str, list[str]] = {}
    feature_columns: list[str] = []
    for tf in timeframes:
        cols = [f"tf_{tf}_{feature}" for feature in HAZEAI_FEATURES]
        tf_feature_columns[tf] = cols
        feature_columns.extend(cols)

    horizon_candles: list[int] = [
        _parse_horizon_candles(f"future_return_{horizon}", timeframe=timeframe)
        for horizon in horizons
    ]

    X_parts: list[np.ndarray] = []
    y_direction_parts: list[np.ndarray] = []
    y_return_parts: list[np.ndarray] = []
    row_pairs_parts: list[np.ndarray] = []
    row_dates_parts: list[np.ndarray] = []

    for pair in pairs:
        base_df = _load_local_ohlcv(
            pair=pair,
            timeframe=timeframe,
            datadir=datadir,
            candle_type=candle_type,
        )
        if len(base_df) < min_bars:
            raise ValueError(
                f"{pair} has insufficient data: {len(base_df)} < {min_bars} bars"
            )
        base_df = base_df.sort_values("date").reset_index(drop=True)

        mark_df = None
        funding_df = None
        if include_mark:
            mark_df = load_pair_history(
                pair=pair,
                timeframe=mark_timeframe,
                datadir=datadir,
                candle_type=CandleType.MARK,
                fill_up_missing=False,
            )
        if include_funding:
            funding_df = load_pair_history(
                pair=pair,
                timeframe=funding_timeframe,
                datadir=datadir,
                candle_type=CandleType.FUNDING_RATE,
                fill_up_missing=False,
            )

        base_ctx = {_PY_SFG_TF_CONTEXT_KEY: timeframe}
        base_df = compute_hazeai_features(
            base_df,
            context=base_ctx,
            fee_bps=fee_bps,
            mark_df=mark_df if include_mark else None,
            funding_df=funding_df if include_funding else None,
        )

        mtf_frames: dict[str, DataFrame] = {}
        for tf in timeframes:
            if tf == timeframe:
                continue
            try:
                mtf_frames[tf] = _load_local_ohlcv(
                    pair=pair,
                    timeframe=tf,
                    datadir=datadir,
                    candle_type=candle_type,
                )
            except Exception:
                continue

        base_df = add_hazeai_timeframe_features(
            base_df,
            base_timeframe=timeframe,
            timeframes=tuple(timeframes),
            mtf_frames=mtf_frames,
            fee_bps=fee_bps,
        )

        missing = [col for col in feature_columns if col not in base_df.columns]
        if missing:
            raise ValueError(f"Requested features not found for {pair}: {missing}")

        direction_labels_list: list[np.ndarray] = []
        return_labels_list: list[np.ndarray] = []
        threshold = float(direction_threshold)
        for horizon_candle in horizon_candles:
            future_return = base_df["close"].shift(-horizon_candle) / base_df["close"] - 1.0
            direction = np.full(len(base_df), -1, dtype=np.int64)
            direction[future_return > threshold] = 2
            direction[future_return < -threshold] = 0
            direction[(future_return >= -threshold) & (future_return <= threshold)] = 1
            direction[future_return.isna()] = -1
            direction_labels_list.append(direction)
            return_labels_list.append(future_return.to_numpy(dtype=np.float32))

        y_direction = np.stack(direction_labels_list, axis=1)
        y_return = np.stack(return_labels_list, axis=1)

        feature_df = base_df[feature_columns].astype(np.float32)
        valid = feature_df.notna().all(axis=1)
        valid &= (y_direction >= 0).all(axis=1)
        valid &= np.isfinite(y_return).all(axis=1)

        if not valid.any():
            raise ValueError(f"No valid rows after feature build for {pair}")

        feature_df = feature_df.loc[valid]
        y_direction = y_direction[valid]
        y_return = y_return[valid]
        row_pairs = np.full(feature_df.shape[0], pair, dtype=object)
        row_dates = base_df.loc[valid, "date"].to_numpy()

        X_by_tf: list[np.ndarray] = []
        for tf in timeframes:
            cols = tf_feature_columns[tf]
            X_by_tf.append(feature_df[cols].to_numpy(dtype=np.float32))
        X_pair = np.stack(X_by_tf, axis=1)

        logger.info(
            "HazeAI pair=%s rows=%d valid=%d",
            pair,
            len(base_df),
            X_pair.shape[0],
        )

        X_parts.append(X_pair)
        y_direction_parts.append(y_direction)
        y_return_parts.append(y_return)
        row_pairs_parts.append(row_pairs)
        row_dates_parts.append(row_dates)

    if not X_parts:
        raise ValueError("No data available after feature build.")

    X = np.concatenate(X_parts, axis=0)
    y_direction = np.concatenate(y_direction_parts, axis=0)
    y_return = np.concatenate(y_return_parts, axis=0)
    row_pairs = np.concatenate(row_pairs_parts, axis=0)
    row_dates = np.concatenate(row_dates_parts, axis=0)

    logger.info("HazeAI dataset built: samples=%d", X.shape[0])

    return HazeAIDataset(
        X=X,
        y_direction=y_direction,
        y_return=y_return,
        feature_names=list(HAZEAI_FEATURES),
        timeframes=list(timeframes),
        horizons=list(horizons),
        timeframe=timeframe,
        horizon_candles=horizon_candles,
        pairs=list(pairs),
        row_pairs=row_pairs,
        row_dates=row_dates,
        direction_threshold=direction_threshold,
    )


__all__ = [
    "SupervisedDataset",
    "MultiHeadDataset",
    "HazeAIDataset",
    "build_supervised_dataset",
    "build_multihead_dataset",
    "build_hazeai_dataset",
]
