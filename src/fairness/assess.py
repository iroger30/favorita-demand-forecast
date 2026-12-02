"""Fairness assessment and mitigation.

A point that has to be made plainly rather than buried. This project predicts grocery
demand. It has no human protected attributes: the data holds no shopper, no age, no
gender and no race, and the Module 3 datasheet records that. Applying demographic parity
to a customer attribute that does not exist would be theatre.

The unit of fairness here is the store and the community it serves, which is what
Module 1 committed to in its fairness objectives and what Module 2 wrote into its
fairness table. Store type stands for store size, cluster for commercial profile, and
city for the community that shops there. City is the closest thing in this data to a
protected attribute, because under-serving a city under-serves the people in it.

Two sets of metrics, because there are two models.

  Regression      error parity. The equalised-odds idea applied to a continuous
                  outcome: accuracy should not depend on group membership.
  Classification  demographic parity difference, equalised odds difference and the
                  disparate impact ratio, in their standard form, on the stockout flag
                  that Module 2 said would carry them.

    python -m src.fairness.assess
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               equalized_odds_difference, selection_rate,
                               false_positive_rate, true_positive_rate)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import mean_absolute_error, f1_score, recall_score

from src.models.dataset import load, prepare, time_split, SENSITIVE
from src.models.metrics import bootstrap_ci

OUT = Path("reports")
ERROR_PARITY_LIMIT = 0.15        # Module 1 Table 1, expressed on the scaled error
DP_LIMIT = 0.10                  # Module 3 threshold, carried forward
DI_FLOOR = 0.80                  # the four-fifths convention


def disparate_impact(y_pred, sensitive) -> float:
    r = pd.Series(np.asarray(y_pred)).groupby(np.asarray(sensitive)).mean()
    r = r[r.index.notna()]
    return float(r.min() / r.max()) if r.max() > 0 else float("nan")


def _gap_interval(y, pred, naive, groups, n: int = 400, seed: int = 0):
    """Bootstrap a 95% interval for the worst-minus-best group MASE gap.

    Module 2 set the rule that no gap is read without its interval, because small
    stores contribute fewer rows and will look worse on sampling noise alone. The
    resample is stratified within group so every group keeps its own sample size.
    """
    rng = np.random.default_rng(seed)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in pd.unique(groups) if pd.notna(g)}
    gaps = []
    for _ in range(n):
        scaled = []
        for g, idx in idx_by_group.items():
            if len(idx) < 30:
                continue
            take = rng.choice(idx, size=len(idx), replace=True)
            den = float(np.mean(np.abs(y[take] - naive[take])))
            if den:
                scaled.append(float(np.mean(np.abs(y[take] - pred[take])) / den))
        if len(scaled) > 1:
            gaps.append(max(scaled) - min(scaled))
    if not gaps:
        return float("nan"), float("nan")
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def regression_fairness(pipe, sp) -> dict:
    pred = pipe.predict(sp.X_test)
    y = sp.y_test.to_numpy()
    naive = sp.meta_test["lag_23"].to_numpy()
    out = {}
    for attr in SENSITIVE:
        mf = MetricFrame(metrics={"MAE": mean_absolute_error,
                                  "rows": lambda a, b: len(a)},
                         y_true=y, y_pred=pred, sensitive_features=sp.g_test[attr])
        by = mf.by_group.copy()
        # scale each group's error by that group's own naive error, so a big store is
        # not penalised for selling more units
        scaled = {}
        for grp in by.index:
            m = (sp.g_test[attr] == grp).to_numpy()
            den = float(np.mean(np.abs(y[m] - naive[m])))
            scaled[grp] = float(np.mean(np.abs(y[m] - pred[m])) / den) if den else np.nan
        by["MASE"] = pd.Series(scaled)
        gap = float(by["MASE"].max() - by["MASE"].min())
        lo, hi = _gap_interval(y, pred, naive, sp.g_test[attr].to_numpy())
        out[attr] = {"table": by.reset_index().rename(columns={attr: "group"}).to_dict("records"),
                     "mase_gap": round(gap, 4), "within_limit": gap <= ERROR_PARITY_LIMIT,
                     "gap_ci_low": round(lo, 4), "gap_ci_high": round(hi, 4),
                     "gap_ci_excludes_limit": bool(lo > ERROR_PARITY_LIMIT),
                     "worst_group": str(by["MASE"].idxmax()), "best_group": str(by["MASE"].idxmin())}
    return out


def classification_fairness(pipe, sp, threshold: float = 0.5) -> dict:
    prob = pipe.predict_proba(sp.X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    y = sp.y_test.to_numpy()
    out = {}
    for attr in SENSITIVE:
        s = sp.g_test[attr]
        mf = MetricFrame(metrics={"selection_rate": selection_rate,
                                  "recall": recall_score,
                                  "false_positive_rate": false_positive_rate,
                                  "true_positive_rate": true_positive_rate},
                         y_true=y, y_pred=pred, sensitive_features=s)
        out[attr] = {
            "by_group": mf.by_group.reset_index().rename(columns={attr: "group"}).to_dict("records"),
            "demographic_parity_difference": round(float(demographic_parity_difference(y, pred, sensitive_features=s)), 4),
            "equalized_odds_difference": round(float(equalized_odds_difference(y, pred, sensitive_features=s)), 4),
            "disparate_impact_ratio": round(disparate_impact(pred, s), 4),
        }
        out[attr]["passes_dp"] = out[attr]["demographic_parity_difference"] <= DP_LIMIT
        out[attr]["passes_di"] = out[attr]["disparate_impact_ratio"] >= DI_FLOOR
    return out


def mitigate(pipe, sp, attr: str = "type") -> dict:
    """Post-processing mitigation with Fairlearn's ThresholdOptimizer.

    Equalised odds is the constraint, because the harm here is a missed stockout warning
    in a small store, which is a recall problem rather than a selection-rate problem.
    The trade-off is stated rather than hidden: a group-specific threshold buys parity
    with overall F1, and it means two stores with the same risk score get different
    warnings, which somebody has to be willing to defend.
    """
    prob = pipe.predict_proba(sp.X_test)[:, 1]
    base_pred = (prob >= 0.5).astype(int)
    y = sp.y_test.to_numpy()
    before = {"f1": float(f1_score(y, base_pred, zero_division=0)),
              "recall": float(recall_score(y, base_pred, zero_division=0)),
              "equalized_odds_difference": float(equalized_odds_difference(y, base_pred, sensitive_features=sp.g_test[attr])),
              "demographic_parity_difference": float(demographic_parity_difference(y, base_pred, sensitive_features=sp.g_test[attr]))}
    try:
        to = ThresholdOptimizer(estimator=pipe, constraints="equalized_odds",
                                objective="balanced_accuracy_score", prefit=True,
                                predict_method="predict_proba")
        to.fit(sp.X_train, sp.y_train, sensitive_features=sp.g_train[attr])
        mit = to.predict(sp.X_test, sensitive_features=sp.g_test[attr], random_state=0)
        after = {"f1": float(f1_score(y, mit, zero_division=0)),
                 "recall": float(recall_score(y, mit, zero_division=0)),
                 "equalized_odds_difference": float(equalized_odds_difference(y, mit, sensitive_features=sp.g_test[attr])),
                 "demographic_parity_difference": float(demographic_parity_difference(y, mit, sensitive_features=sp.g_test[attr]))}
        ok = True; note = None
    except Exception as e:
        after, ok, note = {}, False, str(e)[:200]
    return {"attribute": attr, "constraint": "equalized_odds", "before": before, "after": after,
            "applied": ok, "note": note,
            "trade_off": ("A group-specific threshold buys parity with overall F1 and means two "
                          "stores with the same risk score get different warnings. That is a "
                          "decision for the Data and AI Review Board, not for the modeller.")}


def run():
    d = load()
    reg = joblib.load("models/demand_forecaster.joblib")
    clf = joblib.load("models/stockout_classifier.joblib")

    Xr, yr, gr, mr = prepare(d, "regression"); spr = time_split(Xr, yr, gr, mr)
    Xc, yc, gc, mc = prepare(d, "classification"); spc = time_split(Xc, yc, gc, mc)

    out = {
        "protected_attributes": {
            "human_attributes_present": False,
            "statement": ("This dataset holds no person. There is no age, gender or race to test, "
                          "and the Module 3 datasheet records that. The unit of fairness is the store "
                          "and the community it serves, as Module 1 committed and Module 2 set out."),
            "attributes_used": {"type": "store size, A largest to E smallest",
                                "cluster": "commercial profile",
                                "city": "the community served, the closest proxy to a protected attribute here"},
        },
        "thresholds": {"error_parity_mase_gap": ERROR_PARITY_LIMIT,
                       "demographic_parity_difference": DP_LIMIT,
                       "disparate_impact_ratio_floor": DI_FLOOR},
        "regression_error_parity": regression_fairness(reg, spr),
        "classification_fairness": classification_fairness(clf, spc),
        "mitigation": mitigate(clf, spc, "type"),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "fairness_metrics.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({"regression_gaps": {k: v["mase_gap"] for k, v in out["regression_error_parity"].items()},
                      "classification": {k: {m: v[m] for m in ("demographic_parity_difference",
                                                               "equalized_odds_difference",
                                                               "disparate_impact_ratio")}
                                         for k, v in out["classification_fairness"].items()},
                      "mitigation": {"before": out["mitigation"]["before"], "after": out["mitigation"]["after"]}},
                     indent=2))
    return out


if __name__ == "__main__":
    run()
