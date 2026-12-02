"""Rule 1 from Module 2: no feature may use information dated after the forecast origin.

This is the test that protects every accuracy claim the project will later make. A
backtest that passes while a feature peeks forward looks excellent and means nothing.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd, pytest

FEATURES = Path("data/processed/features.parquet")
pytestmark = pytest.mark.skipif(not FEATURES.exists(),
                                reason="run the pipeline first: python -m pipelines.favorita_flow")


@pytest.fixture(scope="module")
def f():
    return pd.read_parquet(FEATURES)


def test_no_feature_sees_past_the_forecast_origin(f):
    assert (f["source_date"] <= f["forecast_origin"]).all(), "A feature used future information."


def test_every_lag_is_at_or_beyond_the_sixteen_day_horizon(f):
    lags = [int(c.split("_")[1]) for c in f.columns if c.startswith("lag_")]
    assert lags and min(lags) >= 16


def test_the_key_is_unique_after_cleaning(f):
    assert not f.duplicated(subset=["date", "store_nbr", "family"]).any()


def test_no_negative_sales_survive_cleaning(f):
    assert (f["sales"].dropna() >= 0).all()
