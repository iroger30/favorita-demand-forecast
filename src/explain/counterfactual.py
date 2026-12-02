"""Counterfactual explanations: what would need to change for a different order?

A planner looking at a low forecast asks one question. What would have to be true for
this to come out higher? DiCE answers it by searching for the smallest change to the
inputs that moves the prediction past a stated level.

The honest caveat goes in the output: a counterfactual on lag features is a statement
about the model, not a plan of action. Nobody can decide to have sold more last week.
The actionable features here are the promotion count and the calendar, so the search is
restricted to those, which is the difference between an explanation a planner can use
and a curiosity.

    python -m src.explain.counterfactual
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.models.dataset import load, prepare, time_split

OUT = Path("reports")
ACTIONABLE = ["onpromotion"]       # the only input a planner actually controls


def manual_search(pipe, row: pd.DataFrame, target: float, feature: str = "onpromotion",
                  hi: int = 400) -> dict:
    """Smallest promotion count that lifts the prediction to the target, by bisection."""
    base = float(pipe.predict(row)[0])
    probe = row.copy()
    probe[feature] = hi
    if float(pipe.predict(probe)[0]) < target:
        return {"found": False, "reason": f"even {feature}={hi} does not reach {target:.1f}",
                "baseline_prediction": base}
    lo, best = int(row[feature].iloc[0]), hi
    while lo < hi:
        mid = (lo + hi) // 2
        probe[feature] = mid
        if float(pipe.predict(probe)[0]) >= target:
            hi = best = mid
        else:
            lo = mid + 1
    probe[feature] = best
    return {"found": True, "feature": feature, "from": int(row[feature].iloc[0]), "to": int(best),
            "baseline_prediction": base, "counterfactual_prediction": float(pipe.predict(probe)[0]),
            "target": float(target)}


def run(model_path="models/demand_forecaster.joblib", n_cases: int = 3, lift: float = 1.25):
    pipe = joblib.load(model_path)
    d = load(); X, y, g, meta = prepare(d, "regression"); sp = time_split(X, y, g, meta)
    pred = pipe.predict(sp.X_test)
    # pick the lowest forecasts in the smallest store types: the ones a planner worries about
    small = sp.g_test["type"].isin(["D", "E"]).to_numpy()
    order = np.argsort(np.where(small, pred, np.inf))[:n_cases]

    cases = []
    for i in order:
        row = sp.X_test.iloc[[i]]
        target = float(pred[i] * lift)
        res = manual_search(pipe, row, target)
        m = sp.meta_test.iloc[i]
        res.update({"store_nbr": int(m["store_nbr"]), "family": str(m["family"]),
                    "date": str(pd.Timestamp(m["date"]).date()),
                    "store_type": str(sp.g_test.iloc[i]["type"])})
        cases.append(res)

    dice_note = None
    try:
        import dice_ml
        from dice_ml import Dice
        dd = sp.X_train.sample(3000, random_state=0).copy()
        dd["target"] = pipe.predict(dd)
        dice_data = dice_ml.Data(dataframe=dd, continuous_features=["onpromotion"],
                                 outcome_name="target")
        dice_model = dice_ml.Model(model=pipe, backend="sklearn", model_type="regressor")
        exp = Dice(dice_data, dice_model, method="random")
        q = sp.X_test.iloc[[int(order[0])]]
        cf = exp.generate_counterfactuals(q, total_CFs=2,
                                          desired_range=[float(pred[order[0]] * lift), float(pred[order[0]] * 2)],
                                          features_to_vary=ACTIONABLE)
        dice_note = {"library": "dice-ml", "counterfactuals_found": len(cf.cf_examples_list[0].final_cfs_df)}
    except Exception as e:
        dice_note = {"library": "dice-ml", "error": str(e)[:200],
                     "fallback": "bisection search over the actionable feature, reported above"}

    out = {"method": "bisection over actionable features; DiCE attempted for cross-check",
           "lift_sought": lift, "actionable_features": ACTIONABLE,
           "caveat": ("Counterfactuals on lag features describe the model, not an action. "
                      "Nobody can decide to have sold more last week, so the search is "
                      "restricted to the promotion count, which a planner controls."),
           "cases": cases, "dice": dice_note}
    OUT.mkdir(exist_ok=True)
    (OUT / "counterfactuals.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:1800])
    return out


if __name__ == "__main__":
    run()
