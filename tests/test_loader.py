import numpy as np
import pandas as pd
import pytest
from src.loader import load_synthetic, load_btc_1h, COLS


def test_synthetic_schema():
    df = load_synthetic(n_bars=500, seed=1)
    assert list(df.columns) == COLS
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is not None
    assert df.index.is_monotonic_increasing
    assert not df.isna().any().any()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] > 0).all()


def test_synthetic_reproducible():
    a = load_synthetic(n_bars=500, seed=7)
    b = load_synthetic(n_bars=500, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_differs_by_seed():
    a = load_synthetic(n_bars=500, seed=7)
    b = load_synthetic(n_bars=500, seed=8)
    assert not np.allclose(a["close"], b["close"])


def test_btc_cache_roundtrip(tmp_path):
    df = load_synthetic(n_bars=100, seed=1)
    tag = "BTCUSDT_1h_20220101_20220105.csv"
    df.to_csv(tmp_path / tag)
    loaded = load_btc_1h(start="2022-01-01", end="2022-01-05", cache_dir=tmp_path, cache=True)
    pd.testing.assert_frame_equal(loaded.reset_index(), df.reset_index())