"""Turn the Module 3 analysis table into a modelling dataset.

Two prediction tasks share one feature set, because they share one pipeline and one
set of leakage guards.

  Regression      sales sixteen days ahead, per store, family and day. This is the
                  business need from the Module 1 Vision Document.
  Classification  will this store, family and day be a suspected stockout? Module 2
                  named this decision in the fairness table and said that demographic
                  parity and equalised odds would apply to it in their standard form.
                  Building it here is what makes those metrics honest rather than forced.

The split is time-aware. A random split on a time series leaks the future into the
training set through neighbouring days, and the resulting accuracy means nothing.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

HORIZON = 16
NUMERIC = ["lag_16", "lag_17", "lag_23", "lag_30", "roll_mean_28", "roll_std_28",
           "onpromotion", "dcoilwtico", "dayofweek", "cluster"]
BOOLEAN = ["is_holiday", "is_payday", "is_weekend"]
CATEGORICAL = ["family", "type", "city"]
SENSITIVE = ["type", "cluster", "city"]        # Module 1 fairness groups
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL


@dataclass
class Split:
    X_train: pd.DataFrame; y_train: pd.Series
    X_test: pd.DataFrame; y_test: pd.Series
    g_train: pd.DataFrame; g_test: pd.DataFrame      # sensitive attributes
    meta_train: pd.DataFrame; meta_test: pd.DataFrame
    cutoff: pd.Timestamp


def load(path: Path | str = "data/processed/features.parquet") -> pd.DataFrame:
    d = pd.read_parquet(path)
    # leakage guard, carried forward from Module 3 and re-asserted here
    if not (d["source_date"] <= d["forecast_origin"]).all():
        raise ValueError("A feature uses information dated after the forecast origin.")
    return d


def prepare(d: pd.DataFrame, task: str = "regression",
            drop_suspected_stockouts: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Return X, y, sensitive attributes and metadata for one task.

    drop_suspected_stockouts is the fairness lever. A suspected stockout is a zero that
    records an empty shelf rather than absent demand, so training a demand model on it
    teaches the model that the shelf wanted nothing. Dropping those rows removes bad
    labels. It also removes more rows from small stores than from large ones, which is
    why the regression experiments report both settings rather than assuming one.
    """
    d = d.copy()
    d = d[d[NUMERIC].notna().all(axis=1)]                    # lags undefined early in each series
    d = d[~d["structural_zero"]]                             # a family the store never stocks
    if task == "regression":
        if drop_suspected_stockouts:
            d = d[~d["stockout_suspected"]]
        d = d[d["sales"].notna()]
        y = d["sales"].astype(float)
    elif task == "classification":
        y = d["stockout_suspected"].astype(int)
    else:
        raise ValueError(task)
    X = d[FEATURES].copy()
    for c in BOOLEAN:
        X[c] = X[c].astype(int)
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    meta = d[["date", "store_nbr", "family", "sales", "lag_23", "forecast_origin"]].copy()
    return X, y, d[SENSITIVE].copy(), meta


def time_split(X, y, g, meta, test_days: int = HORIZON) -> Split:
    """Hold out the final sixteen days, which is exactly the forecast horizon."""
    cutoff = meta["date"].max() - pd.Timedelta(days=test_days - 1)
    te = meta["date"] >= cutoff
    return Split(X[~te], y[~te], X[te], y[te], g[~te], g[te], meta[~te], meta[te], cutoff)


def rolling_origin_folds(meta: pd.DataFrame, n_folds: int = 4, fold_days: int = HORIZON):
    """Expanding-window folds for tuning. Each validation block is one forecast horizon."""
    end = meta["date"].max() - pd.Timedelta(days=HORIZON)     # the test block stays untouched
    for k in range(n_folds, 0, -1):
        v_end = end - pd.Timedelta(days=(k - 1) * fold_days)
        v_start = v_end - pd.Timedelta(days=fold_days - 1)
        tr = (meta["date"] < v_start).to_numpy().nonzero()[0]
        va = ((meta["date"] >= v_start) & (meta["date"] <= v_end)).to_numpy().nonzero()[0]
        if len(tr) and len(va):
            yield tr, va
