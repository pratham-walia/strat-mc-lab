"""Train / holdout split. The holdout is evaluated ONCE, after selection."""
from __future__ import annotations
import pandas as pd

HOLDOUT_START_DEFAULT = "2026-01-01"
MIN_HOLDOUT_BARS = 2000


def split_train_holdout(df: pd.DataFrame, holdout_start: str = HOLDOUT_START_DEFAULT,
                        min_holdout_bars: int = MIN_HOLDOUT_BARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.Timestamp(holdout_start, tz="UTC")
    train = df[df.index < t]
    holdout = df[df.index >= t]
    if len(holdout) < min_holdout_bars:
        raise ValueError(
            f"Holdout has only {len(holdout)} bars (<{min_holdout_bars}). "
            f"Either move holdout_start earlier or accept a smaller holdout explicitly."
        )
    if train.empty:
        raise ValueError(f"No train bars before {holdout_start}.")
    return train, holdout