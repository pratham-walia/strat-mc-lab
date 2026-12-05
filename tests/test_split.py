import pandas as pd
import pytest
from src.loader import load_synthetic
from src.split import split_train_holdout


def test_split_boundaries():
    df = load_synthetic(n_bars=20000, seed=1)
    train, holdout = split_train_holdout(df, holdout_start="2022-06-01", min_holdout_bars=100)
    assert train.index.max() < pd.Timestamp("2022-06-01", tz="UTC")
    assert holdout.index.min() >= pd.Timestamp("2022-06-01", tz="UTC")
    assert len(train) + len(holdout) == len(df)
    assert set(train.index).isdisjoint(set(holdout.index))


def test_holdout_too_short_raises():
    df = load_synthetic(n_bars=500, seed=1)
    with pytest.raises(ValueError):
        split_train_holdout(df, holdout_start="2022-01-20", min_holdout_bars=1000)