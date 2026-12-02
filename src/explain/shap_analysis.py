"""Global and local explanations with SHAP, plus LIME for a second opinion.

Module 2 chose accumulated local effects over a global SHAP summary for the headline
view, because the lag features are strongly correlated and Shapley values split credit
between correlated features in ways that read as arbitrary. That choice stands, and it
is why this script produces both: the SHAP summary the brief requires, and a dependence
view that does not pretend lag_16 and roll_mean_28 are independent.

    python -m src.explain.shap_analysis
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, shap

from src.models.dataset import load, prepare, time_split, FEATURES

FIG = Path("reports/figures"); OUT = Path("reports")


def _transform(pipe, X):
    """Apply the fitted preprocessor and keep the output feature names."""
    prep = pipe.named_steps["prep"]
    Z = prep.transform(X)
    names = list(prep.get_feature_names_out())
    return pd.DataFrame(Z, columns=names, index=X.index), names


def run(model_path="models/demand_forecaster.joblib", sample=4000, seed=7):
    FIG.mkdir(parents=True, exist_ok=True)
    pipe = joblib.load(model_path)
    d = load()
    X, y, g, meta = prepare(d, "regression")
    sp = time_split(X, y, g, meta)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sp.X_test), min(sample, len(sp.X_test)), replace=False)
    Xs = sp.X_test.iloc[idx]
    Z, names = _transform(pipe, Xs)
    model = pipe.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Z)

    # --- global importance
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT / "shap_global_importance.csv", index=False)

    plt.figure(figsize=(8, 5.4))
    shap.summary_plot(sv, Z, max_display=14, show=False, plot_size=None)
    plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=190, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(7.4, 4.6))
    shap.summary_plot(sv, Z, plot_type="bar", max_display=12, show=False, plot_size=None)
    plt.tight_layout(); plt.savefig(FIG / "shap_bar.png", dpi=190, bbox_inches="tight"); plt.close()

    top = imp.feature.iloc[0]
    plt.figure(figsize=(6.4, 4.2))
    shap.dependence_plot(top, sv, Z, show=False)
    plt.tight_layout(); plt.savefig(FIG / "shap_dependence.png", dpi=190, bbox_inches="tight"); plt.close()

    # --- one local explanation, chosen because it matters: the largest miss on the test set
    pred = pipe.predict(sp.X_test)
    err = np.abs(pred - sp.y_test.to_numpy())
    worst = int(np.argmax(err))
    Zw, _ = _transform(pipe, sp.X_test.iloc[[worst]])
    sw = explainer.shap_values(Zw)[0]
    local = pd.DataFrame({"feature": names, "value": Zw.iloc[0].to_numpy(), "shap": sw}) \
        .assign(abs_shap=lambda t: t.shap.abs()).sort_values("abs_shap", ascending=False).head(10)
    local.to_csv(OUT / "shap_local_worst_case.csv", index=False)

    row = sp.meta_test.iloc[worst]
    ctx = {"date": str(pd.Timestamp(row["date"]).date()), "store_nbr": int(row["store_nbr"]),
           "family": str(row["family"]), "actual": float(row["sales"]), "predicted": float(pred[worst]),
           "base_value": float(explainer.expected_value), "abs_error": float(err[worst])}

    plt.figure(figsize=(7.6, 4.0))
    o = local.sort_values("shap")
    plt.barh(o.feature, o.shap, color=np.where(o.shap > 0, "#B5651D", "#1F3D6B"))
    plt.axvline(0, color="#1F2A24", lw=0.8)
    plt.title(f"Local SHAP: store {ctx['store_nbr']}, {ctx['family']}, {ctx['date']}\n"
              f"predicted {ctx['predicted']:.0f} against actual {ctx['actual']:.0f}", fontsize=9.5)
    plt.xlabel("contribution to the prediction (units)", fontsize=8)
    plt.tick_params(labelsize=8); plt.tight_layout()
    plt.savefig(FIG / "shap_local.png", dpi=190, bbox_inches="tight"); plt.close()

    # --- LIME on the same row, as an independent check
    lime_out = {}
    try:
        from lime.lime_tabular import LimeTabularExplainer
        Ztr, _ = _transform(pipe, sp.X_train.sample(6000, random_state=1))
        lt = LimeTabularExplainer(Ztr.to_numpy(), feature_names=names, mode="regression",
                                  discretize_continuous=True, random_state=0)
        exp = lt.explain_instance(Zw.iloc[0].to_numpy(),
                                  lambda A: model.predict(pd.DataFrame(A, columns=names)),
                                  num_features=8)
        lime_out = {"explanation": [[str(a), float(b)] for a, b in exp.as_list()],
                    "local_r2": float(exp.score), "intercept": float(exp.intercept[0])}
    except Exception as e:
        lime_out = {"error": str(e)[:200]}

    summary = {"model": model_path, "rows_explained": int(len(Z)),
               "top_features": imp.head(8).to_dict("records"),
               "local_case": ctx, "lime": lime_out}
    (OUT / "explainability.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"top_features": imp.head(6).feature.tolist(), "local_case": ctx,
                      "lime_local_r2": lime_out.get("local_r2")}, indent=2, default=str))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="models/demand_forecaster.joblib")
    run(ap.parse_args().model)
