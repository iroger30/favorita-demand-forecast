"""Metrics chosen for the business risk, not for the leaderboard."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)


def mase(y_true, y_pred, y_naive) -> float:
    """Mean absolute scaled error against the seasonal naive forecast from Module 1.

    Below 1.0 means the model beats the naive rule. The Module 1 target is below 0.90.
    """
    denom = np.mean(np.abs(np.asarray(y_true) - np.asarray(y_naive)))
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / denom) if denom else float("nan")


def regression_metrics(y_true, y_pred, y_naive=None) -> dict:
    m = {"MAE": float(mean_absolute_error(y_true, y_pred)),
         "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
         "R2": float(r2_score(y_true, y_pred))}
    if y_naive is not None:
        m["MASE"] = mase(y_true, y_pred, y_naive)
    return m


def classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    m = {"accuracy": float(accuracy_score(y_true, y_pred)),
         "precision": float(precision_score(y_true, y_pred, zero_division=0)),
         "recall": float(recall_score(y_true, y_pred, zero_division=0)),
         "f1": float(f1_score(y_true, y_pred, zero_division=0))}
    if y_prob is not None:
        m["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return m


def bootstrap_ci(y_true, y_pred, fn, n: int = 400, seed: int = 7, alpha: float = 0.05):
    """A point estimate without an interval invites a decision it cannot support."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    idx = np.arange(len(y_true))
    vals = [fn(y_true[s], y_pred[s]) for s in (rng.choice(idx, len(idx), replace=True) for _ in range(n))]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(vals)), float(lo), float(hi)
