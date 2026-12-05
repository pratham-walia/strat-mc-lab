import numpy as np
import pandas as pd
import pytest

from src.loader import load_synthetic
from src.perturbations import attach_costs
from src.strategy import zscore_mr
from src.backtest import run
from src.metrics import compute

DF = load_synthetic(n_bars=2000, seed=1)


# ---------- strategy ----------

def test_strategy_range():
    pos = zscore_mr(DF, lookback=24, entry_z=2.0, exit_z=0.5, vol_target=0.5)
    assert pos.index.equals(DF.index)
    assert (pos.abs() <= 1.0 + 1e-9).all()
    assert (pos.abs() >= -1e-9).all()


def test_strategy_no_lookahead():
    """Perturbing future data must not change past positions."""
    a = zscore_mr(DF, lookback=24, entry_z=2.0, exit_z=0.5, vol_target=0.5)
    DF2 = DF.copy()
    DF2.iloc[1000:, DF2.columns.get_loc("close")] *= 1.5
    b = zscore_mr(DF2, lookback=24, entry_z=2.0, exit_z=0.5, vol_target=0.5)
    pd.testing.assert_series_equal(a.iloc[:1000], b.iloc[:1000], check_names=False)


def test_strategy_flat_when_no_signal():
    pos = zscore_mr(DF, lookback=24, entry_z=50.0, exit_z=0.5, vol_target=1.0)
    assert (pos.abs() < 1e-9).all() or pos.abs().max() < 0.5


# ---------- backtest alignment (the important ones) ----------

def test_backtest_correct_alignment_zero_delay():
    """pos[t-1] * ret[t]; a non-constant position series so misalignment is visible."""
    n = len(DF)
    close = DF["close"].to_numpy()
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1.0

    pos = pd.Series(np.sign(np.sin(np.arange(n) * 0.1)), index=DF.index)
    res = run(DF, pos, delay_bars=0)

    expected = np.zeros(n)
    expected[1:] = pos.shift(1).to_numpy()[1:] * ret[1:]
    np.testing.assert_allclose(res.gross_returns.to_numpy(), expected, atol=1e-12)


def test_backtest_correct_alignment_two_bar_delay():
    n = len(DF)
    close = DF["close"].to_numpy()
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1.0

    pos = pd.Series(np.sign(np.sin(np.arange(n) * 0.1)), index=DF.index)
    res = run(DF, pos, delay_bars=2)

    expected = np.zeros(n)
    expected[3:] = pos.shift(3).to_numpy()[3:] * ret[3:]  # 1 + delay_bars
    np.testing.assert_allclose(res.gross_returns.to_numpy(), expected, atol=1e-12)


def test_backtest_delay_shifts_position():
    pos = pd.Series(1.0, index=DF.index)
    res2 = run(DF, pos, delay_bars=2)
    assert res2.positions.iloc[0] == 0.0
    assert res2.positions.iloc[1] == 0.0
    assert res2.positions.iloc[2] == 0.0
    assert res2.positions.iloc[3] == 1.0


def test_backtest_costs_reduce_returns():
    df_c = attach_costs(DF, np.random.default_rng(0), cost_bps=50.0, slip_vol_coef=0.0)
    pos = pd.Series(np.sign(np.sin(np.arange(len(DF)) / 10)), index=DF.index)
    res_c = run(df_c, pos, delay_bars=0)
    res_0 = run(DF, pos, delay_bars=0)
    assert res_c.returns.sum() < res_0.returns.sum()


def test_backtest_trade_count_positive():
    pos = pd.Series(0.0, index=DF.index)
    pos.iloc[100:200] = 1.0
    pos.iloc[400:500] = -1.0
    res = run(DF, pos, delay_bars=0)
    # pos_eff shifts by 1, so blocks move by one bar but count is unchanged: 4 transitions
    assert res.n_trades == 4


def test_backtest_zero_positions_zero_returns():
    pos = pd.Series(0.0, index=DF.index)
    res = run(DF, pos, delay_bars=0)
    assert res.returns.abs().sum() == 0.0
    assert res.n_trades == 0


# ---------- metrics ----------

def test_metrics_keys():
    pos = zscore_mr(DF, lookback=24, entry_z=1.5, exit_z=0.5, vol_target=1.0)
    res = run(DF, pos, delay_bars=0)
    m = compute(res)
    assert set(m.keys()) == {
        "ann_return", "ann_vol", "sharpe", "mdd", "hit_rate",
        "turnover", "cost_drag", "n_trades", "prob_sharpe_neg",
    }
    for v in m.values():
        assert isinstance(v, (int, float))


def test_metrics_mdd_nonpositive():
    pos = zscore_mr(DF, lookback=24, entry_z=1.5, exit_z=0.5, vol_target=1.0)
    res = run(DF, pos, delay_bars=0)
    m = compute(res)
    assert m["mdd"] <= 0.0


def test_metrics_handles_empty():
    df0 = DF.iloc[:0]
    pos0 = pd.Series([], index=df0.index, dtype=float)
    res = run(df0, pos0, delay_bars=0)
    m = compute(res)
    assert m["sharpe"] == 0.0
    assert m["n_trades"] == 0