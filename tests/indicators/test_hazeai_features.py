from haze.indicators.ml_features import (
    HAZEAI_FEATURES,
    HAZEAI_TIMEFRAMES,
    hazeai_output_columns,
)


def test_hazeai_feature_list_size() -> None:
    assert len(HAZEAI_FEATURES) == 50


def test_hazeai_timeframes_count() -> None:
    assert len(HAZEAI_TIMEFRAMES) == 12


def test_hazeai_output_columns() -> None:
    cols = hazeai_output_columns("1h", prefix="hazeai")
    assert cols["bear"] == "hazeai_dir_1h_bear"
    assert cols["neutral"] == "hazeai_dir_1h_neutral"
    assert cols["bull"] == "hazeai_dir_1h_bull"
    assert cols["ret"] == "hazeai_ret_1h"
