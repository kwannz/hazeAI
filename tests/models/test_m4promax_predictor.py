import numpy as np
import pandas as pd
import pytest
from dataclasses import dataclass

pytest.importorskip("mlx")

from haze.models.m4promax import M4ProMaxPredictor
from haze.models.training.mlx_trainer import (
    MlxMlpConfig,
    load_mlx_artifact,
    predict_mlx_mlp,
    train_mlx_mlp,
)


@dataclass(frozen=True)
class DummyDataset:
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


def _build_dataset(label_name: str) -> DummyDataset:
    rng = np.random.default_rng(42)
    n_rows = 24
    n_features = 3
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    y = rng.normal(size=n_rows).astype(np.float32)
    pairs = ["BTC/USDT", "ETH/USDT"]
    row_pairs = np.array([pairs[i % 2] for i in range(n_rows)])
    row_dates = np.arange(n_rows)
    return DummyDataset(
        X=X,
        y=y,
        feature_names=[f"f{i}" for i in range(n_features)],
        label_name=label_name,
        timeframe="5m",
        horizon_candles=12,
        pairs=pairs,
        row_pairs=row_pairs,
        row_dates=row_dates,
    )


def test_train_load_predict_roundtrip_regression(tmp_path):
    dataset = _build_dataset("future_return_3h")
    config = MlxMlpConfig(
        hidden_sizes=[8],
        epochs=1,
        batch_size=8,
        train_frac=0.5,
        val_frac=0.25,
        patience=1,
    )

    train_mlx_mlp(dataset, config=config, output_dir=tmp_path)
    model, metadata = load_mlx_artifact(tmp_path)

    preds = predict_mlx_mlp(model, metadata, dataset.X[:5])
    assert preds.shape == (5,)


def test_m4promax_predictor_dataframe(tmp_path):
    dataset = _build_dataset("future_return_3h")
    config = MlxMlpConfig(
        hidden_sizes=[8],
        epochs=1,
        batch_size=8,
        train_frac=0.5,
        val_frac=0.25,
        patience=1,
    )

    train_mlx_mlp(dataset, config=config, output_dir=tmp_path)

    predictor = M4ProMaxPredictor(tmp_path, feature_names=dataset.feature_names)
    df = pd.DataFrame(dataset.X, columns=dataset.feature_names)
    df.loc[0, dataset.feature_names[0]] = np.nan

    out = predictor.predict_dataframe(df, output_column="ml_pred")
    assert "ml_pred" in out.columns
    assert np.isnan(out["ml_pred"].iloc[0])
    assert out["ml_pred"].iloc[1:].notna().any()

    with pytest.raises(ValueError):
        predictor.predict_dataframe(df.drop(columns=[dataset.feature_names[0]]))


def test_predict_mlx_mlp_classification_range(tmp_path):
    rng = np.random.default_rng(7)
    n_rows = 20
    n_features = 2
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    y = rng.integers(0, 2, size=n_rows).astype(np.float32)
    dataset = DummyDataset(
        X=X,
        y=y,
        feature_names=[f"f{i}" for i in range(n_features)],
        label_name="future_direction_3h",
        timeframe="5m",
        horizon_candles=12,
        pairs=["BTC/USDT"],
        row_pairs=np.array(["BTC/USDT"] * n_rows),
        row_dates=np.arange(n_rows),
    )

    config = MlxMlpConfig(
        hidden_sizes=[8],
        epochs=1,
        batch_size=8,
        train_frac=0.6,
        val_frac=0.2,
        patience=1,
    )
    train_mlx_mlp(dataset, config=config, output_dir=tmp_path)
    model, metadata = load_mlx_artifact(tmp_path)

    preds = predict_mlx_mlp(model, metadata, dataset.X[:6])
    assert preds.shape == (6,)
    assert np.all(preds >= 0.0)
    assert np.all(preds <= 1.0)
