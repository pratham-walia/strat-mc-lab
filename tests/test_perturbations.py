import numpy as np
import pandas as pd
import pytest

from src.loader import load_synthetic
from src.perturbations import (
    add_return_noise, vol_regime_shift, poisson_jumps,
    drop_bars, attach_costs, execution_delay, swap_bars, COLS,
)

DF = load_synthetic(n_bars=500, seed=1)


def _assert_ohlc(df):
    assert list(df.columns)[:5] == COLS
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert not df[COLS].isna().any().any()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"]  <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] > 0).all()


def test_noise_identity_when_zero():
    out = add_return_noise(DF, np.random.default_rng(0), sigma=0.0)
    pd.testing.assert_frame_equal(out, DF)


def test_noise_preserves_contract():
    out = add_return_noise(DF, np.random.default_rng(0), sigma=0.005)
    _assert_ohlc(out)
    assert out["close"].iloc[0] == pytest.approx(DF["close"].iloc[0])  # first bar anchored


def test_vol_shift_identity_when_one():
    out = vol_regime_shift(DF, np.random.default_rng(0), multiplier=1.0)
    pd.testing.assert_frame_equal(out, DF)


def test_vol_shift_preserves_contract():
    out = vol_regime_shift(DF, np.random.default_rng(0), multiplier=2.0)
    _assert_ohlc(out)


def test_poisson_jumps_identity_when_zero_intensity():
    out = poisson_jumps(DF, np.random.default_rng(0), intensity=0.0, size=0.01)
    pd.testing.assert_frame_equal(out, DF)


def test_poisson_jumps_moves_close_up():
    out = poisson_jumps(DF, np.random.default_rng(3), intensity=0.1, size=0.01)
    _assert_ohlc(out)
    diff = out["close"] - DF["close"]
    assert (diff >= -1e-9).all()  # only up-jumps with positive size
    assert (diff > 0).any()


def test_drop_bars_no_missing():
    out = drop_bars(DF, np.random.default_rng(0), p_missing=0.0)
    pd.testing.assert_frame_equal(out, DF)


def test_drop_bars_reduces_rows():
    out = drop_bars(DF, np.random.default_rng(0), p_missing=0.2)
    assert 0 < len(out) < len(DF)
    _assert_ohlc(out)


def test_attach_costs_adds_column():
    out = attach_costs(DF, np.random.default_rng(0), cost_bps=10.0, slip_vol_coef=0.0)
    assert "cost_bps" in out.columns
    assert np.allclose(out["cost_bps"].values, 10.0)


def test_attach_costs_vol_proportional_increases():
    out = attach_costs(DF, np.random.default_rng(0), cost_bps=10.0, slip_vol_coef=1.0)
    assert (out["cost_bps"] >= 10.0 - 1e-9).all()
    assert (out["cost_bps"] > 10.0 + 1e-6).any()


def test_execution_delay_returns_int():
    assert execution_delay(0) == 0
    assert execution_delay(3) == 3
    assert isinstance(execution_delay(2), int)


def test_swap_bars_identity_when_zero():
    out = swap_bars(DF, np.random.default_rng(0), p_swap=0.0)
    pd.testing.assert_frame_equal(out, DF)


def test_swap_bars_preserves_contract():
    out = swap_bars(DF, np.random.default_rng(1), p_swap=0.1)
    _assert_ohlc(out)


def test_rng_reproducibility():
    a = add_return_noise(DF, np.random.default_rng(42), sigma=0.003)
    b = add_return_noise(DF, np.random.default_rng(42), sigma=0.003)
    pd.testing.assert_frame_equal(a, b)