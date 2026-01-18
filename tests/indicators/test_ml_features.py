import numpy as np
import pandas as pd

from haze.indicators.ml_features import (
    add_distance_features,
    build_mtf_context,
    compute_baseline_features,
    ensure_timestamp_column,
    merge_mark_funding_features,
)


def _sample_df(rows: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=rows, freq="5min", tz="UTC")
    base = np.linspace(100, 120, rows)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": base,
            "high": base * 1.01,
            "low": base * 0.99,
            "close": base * 1.002,
            "volume": np.linspace(10, 50, rows),
        }
    )
    return df


def test_baseline_features_columns():
    df = _sample_df()
    df = compute_baseline_features(df, fee_bps=4.0)
    expected = {
        "ret_1",
        "logret_1",
        "atr_pct",
        "vol_48",
        "volume_z_48",
        "trend_strength",
        "regime_id",
        "cost_bps",
        "liq_score",
        "vwap_48",
        "price_vs_vwap_48",
    }
    assert expected.issubset(set(df.columns))


def test_distance_features_columns():
    df = _sample_df()
    df["ai_st_supertrend"] = df["close"] * 0.99
    df["atr2_stop_loss"] = df["close"] * 0.98
    df["pivot_entry"] = df["close"] * 1.01
    df = add_distance_features(df)
    assert "ai_st_dist" in df.columns
    assert "atr2_stop_dist" in df.columns
    assert "pivot_entry_dist" in df.columns


def test_build_mtf_context():
    df = ensure_timestamp_column(_sample_df())
    ctx = build_mtf_context(base_df=df, base_timeframe="5m", mtf_frames={"1m": df})
    assert ctx["timeframe"] == "5m"
    assert "mtf" in ctx
    assert "1m" in ctx["mtf"]
    assert "1d" in ctx["mtf"]
    assert "1w" in ctx["mtf"]


def test_merge_mark_funding_features_defaults():
    df = _sample_df(rows=3)
    merged = merge_mark_funding_features(df)
    assert "basis" in merged.columns
    assert "funding_rate" in merged.columns
    assert (merged["basis"] == 0.0).all()
    assert (merged["funding_rate"] == 0.0).all()


def test_merge_mark_funding_features_with_data():
    df = _sample_df(rows=3)
    mark_df = df[["date", "open"]].copy()
    mark_df["open"] = df["open"] * 1.01
    funding_df = df[["date", "open"]].copy()
    funding_df["open"] = 0.0003
    merged = merge_mark_funding_features(df, mark_df=mark_df, funding_df=funding_df)
    expected_basis = (merged["mark_price"] - merged["close"]) / merged["close"]
    assert np.allclose(merged["basis"].to_numpy(), expected_basis.to_numpy(), equal_nan=True)
    assert (merged["funding_rate"] == 0.0003).all()
