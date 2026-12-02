"""Sensitivity analysis: how much does the forecast move when the inputs move?

Three perturbations, each chosen because it maps to something that actually goes wrong
in a grocery operation rather than to a statistical convention.

  Promotion misreported   a category manager enters the wrong count, or the calendar
                          arrives late. Test plus and minus ten promotions.
  Stale lags              the sales feed is a day behind, so lag_16 carries lag_17's
                          value. Test a one-day shift.
  Oil price missing       the feed drops and the forward fill runs past its limit.
                          Test the column set to its median.

A model whose forecast swings on a data entry error is not ready for a planner to trust.

    python -m src.models.sensitivity
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.models.dataset import load, prepare, time_split
from src.models.metrics import regression_metrics

OUT = Path("reports")


def run(model_path="models/demand_forecaster.joblib"):
    pipe = joblib.load(model_path)
    d = load(); X, y, g, meta = prepare(d, "regression"); sp = time_split(X, y, g, meta)
    base = pipe.predict(sp.X_test)
    naive = sp.meta_test["lag_23"].to_numpy()
    base_m = regression_metrics(sp.y_test, base, naive)

    scenarios = {}

    def add(name, Xp, description):
        p = pipe.predict(Xp)
        m = regression_metrics(sp.y_test, p, naive)
        scenarios[name] = {"description": description,
                           "mean_abs_change_units": float(np.mean(np.abs(p - base))),
                           "median_pct_change": float(np.median(np.abs(p - base) / np.maximum(base, 1)) * 100),
                           "MASE": m["MASE"], "MASE_delta": round(m["MASE"] - base_m["MASE"], 4),
                           "MAE": m["MAE"]}

    for delta in (-10, 10):
        Xp = sp.X_test.copy()
        Xp["onpromotion"] = (Xp["onpromotion"] + delta).clip(lower=0)
        add(f"promotion_{'plus' if delta > 0 else 'minus'}_{abs(delta)}", Xp,
            f"promotion count misreported by {abs(delta)}")

    Xp = sp.X_test.copy()
    Xp["lag_16"] = Xp["lag_17"]
    add("stale_feed_one_day", Xp, "sales feed one day behind, so lag_16 carries lag_17")

    Xp = sp.X_test.copy()
    Xp["dcoilwtico"] = float(sp.X_train["dcoilwtico"].median())
    add("oil_feed_missing", Xp, "oil price feed drops and falls back to the median")

    Xp = sp.X_test.copy()
    Xp["roll_mean_28"] = Xp["roll_mean_28"] * 1.10
    add("rolling_mean_plus_10pct", Xp, "recent average overstated by a tenth")

    worst = max(scenarios, key=lambda k: abs(scenarios[k]["MASE_delta"]))
    out = {"baseline": base_m, "scenarios": scenarios, "most_sensitive_to": worst,
           "reading": ("The forecast should move when a real driver moves and stay still when a "
                       "feed glitches. A large swing on the stale-feed scenario would mean the "
                       "model is leaning on one lag rather than on the pattern.")}
    OUT.mkdir(exist_ok=True)
    (OUT / "sensitivity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
