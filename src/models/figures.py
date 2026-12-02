"""Figures for the Module 4 validation report. One figure per claim."""
from __future__ import annotations
import json
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.metrics import roc_curve, auc, confusion_matrix
from src.models.dataset import load, prepare, time_split

plt.rcParams["font.family"] = "Carlito"
INK, N, O, G, RED, GRN = "#1F2A24", "#1F3D6B", "#B5651D", "#605E5C", "#B23A3A", "#2E7D4F"
FIG = Path("reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open("reports/model_results.json"))


def _clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(labelsize=8, length=0)


def model_comparison():
    rows = []
    for k, v in R["regression_clean_labels"].items():
        rows.append({"model": k.replace("_clean_labels", ""), "MASE": v["MASE"], "MAE": v["MAE"]})
    t = pd.DataFrame(rows).sort_values("MASE")
    fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=200)
    cols = [GRN if m == t.MASE.min() else (G if "naive" in n else N) for n, m in zip(t.model, t.MASE)]
    ax.barh(t.model, t.MASE, color=cols, height=.6)
    for i, (m, v) in enumerate(zip(t.model, t.MASE)):
        ax.text(v + .006, i, f"{v:.3f}", va="center", fontsize=8.4, fontweight="bold",
                color=GRN if v == t.MASE.min() else INK)
    ax.axvline(1.0, color=G, ls="--", lw=1.0); ax.text(1.005, -0.45, "seasonal naive = 1.00", fontsize=7, color=G)
    ax.axvline(0.90, color=RED, ls="--", lw=1.0); ax.text(0.905, len(t) - 0.4, "Module 1 target 0.90", fontsize=7, color=RED)
    ax.set_xlim(0, max(1.12, t.MASE.max() * 1.1)); ax.set_xticks([])
    ax.set_title("Regression candidates, MASE on the held-out sixteen days (lower is better)",
                 fontsize=9.5, loc="left", color=INK, fontweight="bold")
    _clean(ax); fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", bbox_inches="tight"); plt.close(fig)


def residuals_and_fit():
    pipe = joblib.load("models/demand_forecaster.joblib")
    d = load(); X, y, g, m = prepare(d, "regression"); sp = time_split(X, y, g, m)
    pred = pipe.predict(sp.X_test); act = sp.y_test.to_numpy()
    res = act - pred
    fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.5), dpi=200)
    k = np.random.default_rng(0).choice(len(act), min(6000, len(act)), replace=False)
    ax[0].scatter(pred[k], act[k], s=3, alpha=.18, color=N, edgecolors="none")
    lim = [0, np.percentile(act, 99.5)]
    ax[0].plot(lim, lim, color=RED, lw=1.1, ls="--")
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("predicted units", fontsize=8); ax[0].set_ylabel("actual units", fontsize=8)
    ax[0].set_title("Predicted against actual", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    ax[1].scatter(pred[k], res[k], s=3, alpha=.18, color=O, edgecolors="none")
    ax[1].axhline(0, color=INK, lw=.9)
    ax[1].set_xlim(lim); ax[1].set_xlabel("predicted units", fontsize=8); ax[1].set_ylabel("residual", fontsize=8)
    ax[1].set_title("Residuals against the forecast", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    ax[2].hist(res[np.abs(res) < np.percentile(np.abs(res), 99)], bins=60, color=N)
    ax[2].axvline(0, color=RED, lw=1.0)
    ax[2].set_xlabel("residual (units)", fontsize=8); ax[2].set_yticks([])
    ax[2].set_title(f"Residual distribution, median {np.median(res):+.1f}", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    for a in ax: _clean(a)
    fig.tight_layout(); fig.savefig(FIG / "residuals.png", bbox_inches="tight"); plt.close(fig)
    return {"bias_units": float(np.mean(res)), "median_residual": float(np.median(res))}


def classifier_plots():
    pipe = joblib.load("models/stockout_classifier.joblib")
    d = load(); X, y, g, m = prepare(d, "classification"); sp = time_split(X, y, g, m)
    prob = pipe.predict_proba(sp.X_test)[:, 1]; pred = (prob >= .5).astype(int); yt = sp.y_test.to_numpy()
    fpr, tpr, _ = roc_curve(yt, prob); a = auc(fpr, tpr)
    cm = confusion_matrix(yt, pred)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
    ax[0].plot(fpr, tpr, color=N, lw=2.0, label=f"stockout classifier, AUC {a:.3f}")
    ax[0].plot([0, 1], [0, 1], color=G, ls="--", lw=1.0, label="majority class, AUC 0.500")
    ax[0].set_xlabel("false positive rate", fontsize=8); ax[0].set_ylabel("true positive rate", fontsize=8)
    ax[0].legend(fontsize=8, frameon=False, loc="lower right")
    ax[0].set_title("ROC curve, stockout risk", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    im = ax[1].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                       color="white" if cm[i, j] > cm.max() / 2 else INK, fontweight="bold")
    ax[1].set_xticks([0, 1], ["predicted no", "predicted yes"], fontsize=8)
    ax[1].set_yticks([0, 1], ["actual no", "actual yes"], fontsize=8)
    ax[1].set_title("Confusion matrix at a 0.5 threshold", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    for s in ax[1].spines.values(): s.set_visible(False)
    _clean(ax[0]); ax[1].tick_params(length=0)
    fig.tight_layout(); fig.savefig(FIG / "classifier.png", bbox_inches="tight"); plt.close(fig)
    return {"auc": float(a)}


def fairness_plots():
    f = json.load(open("reports/fairness_metrics.json"))
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.4), dpi=200)
    t = pd.DataFrame(f["regression_error_parity"]["type"]["table"]).sort_values("group")
    cols = [RED if gq in ("D", "E") else N for gq in t.group]
    ax[0].bar(t.group.astype(str), t.MASE, color=cols, width=.6)
    for i, v in enumerate(t.MASE): ax[0].text(i, v + .004, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax[0].set_title("Error parity: MASE by store type", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    ax[0].set_yticks([]); ax[0].set_ylim(0, max(t.MASE) * 1.25)
    gaps = [(k.title(), f["regression_error_parity"][k]["mase_gap"]) for k in ("type", "cluster", "city")]
    lim = f["thresholds"]["error_parity_mase_gap"]
    ax[1].barh([g for g, _ in gaps][::-1], [v for _, v in gaps][::-1],
               color=[GRN if v <= lim else RED for _, v in gaps][::-1], height=.5)
    for i, (_, v) in enumerate(gaps[::-1]):
        ax[1].text(v + .004, i, f"{v:.3f} {'pass' if v <= lim else 'FAIL'}", va="center", fontsize=8,
                   fontweight="bold", color=GRN if v <= lim else RED)
    ax[1].axvline(lim, color=INK, ls="--", lw=1.0)
    ax[1].text(lim + .003, -.42, f"Module 1 limit {lim}", fontsize=7, color=INK)
    ax[1].set_xlim(0, max(max(v for _, v in gaps) * 1.5, lim * 1.6)); ax[1].set_xticks([])
    ax[1].set_title("Regression: MASE gap against the Module 1 limit", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    c = f["classification_fairness"]["type"]
    bg = pd.DataFrame(c["by_group"]).sort_values("group")
    cols2 = [RED if s > .5 else N for s in bg.selection_rate]
    ax[2].bar(bg.group.astype(str), bg.selection_rate, color=cols2, width=.6)
    for i, v in enumerate(bg.selection_rate):
        ax[2].text(i, v + .022, f"{v:.3f}" if v < .5 else "1.000", ha="center", fontsize=8, fontweight="bold")
    ax[2].axhline(0.0412, color=G, ls="--", lw=.9)
    ax[2].text(2.0, .20, "dashed line: actual stockout rate in the test window, 4.1% of days", fontsize=7, color=G, ha="center")
    ax[2].set_yticks([]); ax[2].set_ylim(0, 1.2)
    ax[2].set_title("Stockout classifier: share of days flagged, by store type",
                    fontsize=9.5, loc="left", color=INK, fontweight="bold")
    ax[2].text(0, -.17, f"Demographic parity difference {c['demographic_parity_difference']:.3f}  ·  "
                        f"equalised odds difference {c['equalized_odds_difference']:.3f}  ·  "
                        f"disparate impact ratio {c['disparate_impact_ratio']:.4f} (floor 0.80)",
               transform=ax[2].transAxes, fontsize=7.2, color=RED)
    for a in ax: _clean(a)
    fig.tight_layout(); fig.savefig(FIG / "fairness.png", bbox_inches="tight"); plt.close(fig)


def sensitivity_plot():
    s = json.load(open("reports/sensitivity.json"))
    t = pd.DataFrame(s["scenarios"]).T.reset_index().rename(columns={"index": "scenario"})
    t = t.sort_values("MASE_delta")
    fig, ax = plt.subplots(figsize=(7.8, 3.0), dpi=200)
    lab = [x.replace("_", " ") for x in t.scenario]
    ax.barh(lab, t.MASE_delta.astype(float), color=[RED if abs(v) > .02 else N for v in t.MASE_delta.astype(float)], height=.55)
    vmax = float(t.MASE_delta.astype(float).max())
    for i, v in enumerate(t.MASE_delta.astype(float)):
        ax.text(max(v, 0) + vmax * 0.02, i, f"{v:+.4f}", va="center",
                ha="left", fontsize=8, fontweight="bold")
    ax.axvline(0, color=INK, lw=.9)
    ax.set_xlim(-vmax * 0.02, vmax * 1.22)
    ax.set_title("Sensitivity: change in MASE under each input fault", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    ax.set_xticks([]); _clean(ax)
    fig.tight_layout(); fig.savefig(FIG / "sensitivity.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    model_comparison()
    print(residuals_and_fit())
    print(classifier_plots())
    fairness_plots()
    sensitivity_plot()
    print("figures written")
