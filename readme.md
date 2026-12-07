# strat-mc-lab — Monte Carlo strategy robustness lab

A framework for stress-testing a trading strategy's parameter choices against
perturbations (noise, jumps, missing bars, vol regimes, costs, swaps) and
bootstrap resampling, then validating the MC-selected parameters on a held-out
period.

**The strategy is a fixture. The deliverable is the harness.**

Domain: long-horizon trading on daily/1h bars. Explicitly NOT tick-level, NOT
order-book, NOT nanosecond latency. Cost and execution delay are modeled at the
bar level.

---

## The finding

On BTCUSDT 1h data (2022-01-01 → 2025-12-31 train, 2026-01-01 → 2026-12-05
holdout, 35,063 train bars / 8,113 holdout bars), we ran a z-score mean-reversion
fixture over a 6-point param grid × 12 perturbation configs × 20 block-bootstrap
seeds (1,440 MC runs total).

**Naive selection** (argmax raw train Sharpe) picked param 1 with train Sharpe
**1.13**. Under MC, param 1's median Sharpe collapsed to **−0.27** (p5 −1.51) —
the *worst* of the six param sets.

**MC-robust selection** (argmax median Sharpe s.t. trade-count parity) picked
param 2, median Sharpe **0.07** (p5 −0.85).

On the untouched 2026 holdout (one-shot evaluation, no re-tuning):

| candidate   | lookback | entry_z | exit_z | vol_target | total_return | sharpe | mdd    | trades |
|:------------|---------:|--------:|-------:|-----------:|-------------:|-------:|-------:|-------:|
| A naive     |       24 |     2.5 |    1.0 |        0.5 |      **−29.8%** | **−1.40** | −40.4% |    405 |
| B MC-robust |       48 |     2.0 |    0.5 |        0.5 |      **+10.7%** | **+0.49** | −36.9% |    345 |

The naive winner lost 30% of capital on the holdout. The MC-robust candidate
returned +11%. The direction is consistent with the MC prediction (param 1 was
the worst under perturbation); the *magnitude* is one year and should not be
over-interpreted — Sharpe standard error over 11 months is ≈ 1.0.

The pipeline's value: it killed a strategy that a single-path backtest
cheerfully labeled "Sharpe 1.13" before that strategy could be traded.

---

## How it works

    load BTCUSDT 1h → split train/holdout → for each seed:
        block-bootstrap returns (size 20) → for each perturb × param:
            apply perturb → zscore_mr → backtest (cost 10bps, delay shift)
            → metrics
    → aggregate per param: median Sharpe, p5 Sharpe, median trades
    → select candidate by pre-registered rule
    → ONE-SHOT holdout eval of A (naive) and B (MC-robust)

Perturbations (all pure `f(df, rng, cfg) → df`):
- Gaussian return noise
- Vol regime shift (random contiguous stretch)
- Poisson jumps (+size on close, propagate to next open)
- Missing bars / gaps (drop with prob p)
- Fixed + vol-proportional cost model (attached as `cost_bps` column)
- Execution delay (integer bar shift, applied in backtest)
- Adjacent-bar close swap (adversarial)

Bootstrap: block (default, size 20) or iid.

---

## Pre-registration log

**Original rule (set before any MC run):**
- Candidate A = argmax raw train Sharpe.
- Candidate B = argmax median Sharpe s.t. `p5 Sharpe > 0` AND
  `n_trades ∈ [0.7·T_naive, 1.3·T_naive]`.

**Deviation logged 2026-12-05, before any holdout evaluation:**
- No param satisfied `p5 > 0` (best median 0.067, its p5 = −0.85).
- Rule was relaxed to: Candidate B = argmax median Sharpe s.t. trade parity only.
- This deviation was recorded in `src/holdout.py` header *before* the holdout
  was read. The holdout was evaluated once, for both candidates, in a single
  process; no re-tuning after.

---

## Running

    python run.py single      # naive baseline on train, print metrics
    python run.py mc          # MC grid on train (~3-6 min single-threaded)
    python run.py report      # re-render figures from saved parquet
    python run.py holdout     # ONE-SHOT A vs B holdout comparison

Config in `configs/mc.yaml`. Data cached to `data/BTCUSDT_1h_*.csv` on first
`load()` call; subsequent runs are offline.

Dependencies: `numpy pandas scipy matplotlib pyyaml requests pyarrow tabulate pytest`.

---

## Repo layout

    strat-mc-lab/
      src/
        loader.py         # Binance klines + synthetic GBM/regimes/jumps
        cache.py          # CSV cache I/O (isolated)
        split.py          # train/holdout split with thinness guard
        perturbations.py  # 7 pure perturbations + execution_delay
        strategy.py       # z-score mean reversion (the fixture)
        backtest.py       # no-lookahead PnL + costs + delay
        metrics.py        # ann_ret, Sharpe, MDD, hit, turnover, cost_drag, n_trades
        montecarlo.py     # seeds × perturb × param → flat DataFrame
        selection.py      # naive baseline + MC-robust picker (with deviation log)
        holdout.py        # one-shot A vs B holdout eval (with deviation log)
        sensitivity.py    # degradation matrix + Δ Sharpe
        report.py         # heatmap, bars, distributions, findings.md
      configs/            # base.yaml, mc.yaml
      tests/              # 49 tests
      data/               # cached CSVs (gitignored)
      results/            # parquet, figs, findings.md, winner.json, holdout_comparison.{json,md}
      run.py              # CLI: single | mc | report | holdout

---

## Example output

The chart below is generated from synthetic demo data (a normal distribution, mean 0.08%, std 2%) purely to demonstrate the plotting pipeline. Swap in real simulated path returns to get meaningful results.

<img width="1200" height="600" alt="bb5d8961-eb88-44dc-8399-5e719b108614" src="https://github.com/user-attachments/assets/124f4f5b-3527-44e0-b232-720823f78dbb" />
