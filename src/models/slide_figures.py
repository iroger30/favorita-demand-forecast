"""Business-facing charts for the Module 5 stakeholder deck.

Deliberately plainer than the charts in the validation report. Each one carries a
single message, has no jargon in its labels, and is sized for a 13.3 by 7.5 inch
slide. Written to reports/figures/slide_*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Carlito", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b9c4c9", "axes.labelcolor": "#14242e",
    "xtick.color": "#4a5f6b", "ytick.color": "#4a5f6b", "text.color": "#14242e",
    "figure.facecolor": "white", "axes.facecolor": "white",
})

INK, GREY, GOOD, BAD, WARN = "#14242e", "#90a2ab", "#0f6b5c", "#b03a2e", "#c8871e"
OUT = Path("reports/figures")
REP = Path("reports")


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"slide_{name}.png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  slide_{name}.png")


def accuracy_headline() -> None:
    """One bar each for the current rule and the model, in units a planner knows."""
    r = json.loads((REP / "model_results.json").read_text())["best_regressor"]
    naive_mae = r["MAE"] / r["MASE"]
    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    bars = ax.bar(["Ordering rule used today", "Forecast model"], [naive_mae, r["MAE"]],
                  color=[GREY, GOOD], width=0.46)
    for b, v in zip(bars, [naive_mae, r["MAE"]]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.32, f"{v:.1f} units",
                ha="center", fontsize=14, fontweight="bold")
    ax.annotate("", xy=(1, r["MAE"] + 1.6), xytext=(0, naive_mae + 1.6),
                arrowprops=dict(arrowstyle="->", color=BAD, lw=1.8))
    ax.text(0.5, naive_mae + 2.4, f"{(1 - r['MASE']) * 100:.0f}% less error",
            ha="center", fontsize=13, fontweight="bold", color=BAD)
    ax.set_ylabel("Average miss per product line per day")
    ax.set_ylim(0, naive_mae * 1.33)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=12)
    _save(fig, "accuracy")


def metric_flip() -> None:
    """The chart that carries the fairness argument: bars fall, line rises."""
    g = pd.read_csv(REP.parent / "dashboard" / "data" / "group_accuracy.csv")
    t = g[g.attribute == "type"].sort_values("group")
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    ax.bar(t.group, t.MAE, color=GREY, width=0.52, label="Average miss, in units")
    for x, v in zip(range(len(t)), t.MAE):
        ax.text(x, v + 0.14, f"{v:.1f}", ha="center", fontsize=11, color="#4a5f6b")
    ax.set_ylabel("Average miss, in units")
    ax.set_ylim(0, t.MAE.max() * 1.3)
    ax.set_xlabel("Store format, A largest to E smallest")

    ax2 = ax.twinx()
    ax2.plot(range(len(t)), t.MASE, color=BAD, lw=3, marker="o", ms=9,
             label="Miss against each format's own baseline")
    for x, v in zip(range(len(t)), t.MASE):
        ax2.text(x, v + 0.035, f"{v:.2f}", ha="center", fontsize=11,
                 fontweight="bold", color=BAD)
    ax2.set_ylim(0, 0.78)
    ax2.set_ylabel("Scaled miss", color=BAD)
    ax2.tick_params(axis="y", colors=BAD)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(BAD)

    ax.text(0.02, 0.94, "Read the bars: smallest stores look best served",
            transform=ax.transAxes, fontsize=11, color="#4a5f6b")
    ax.text(0.02, 0.86, "Read the line: smallest stores are served worst",
            transform=ax.transAxes, fontsize=11, color=BAD, fontweight="bold")
    _save(fig, "metric_flip")


def fairness_gaps() -> None:
    """Three gaps against the limit the Board agreed before modelling began."""
    f = json.loads((REP / "fairness_metrics.json").read_text())
    limit = f["thresholds"]["error_parity_mase_gap"]
    names = {"type": "Store format", "cluster": "Commercial cluster", "city": "City"}
    keys = list(f["regression_error_parity"])
    vals = [f["regression_error_parity"][k]["mase_gap"] for k in keys]
    los = [f["regression_error_parity"][k]["gap_ci_low"] for k in keys]
    his = [f["regression_error_parity"][k]["gap_ci_high"] for k in keys]

    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    y = np.arange(len(keys))
    ax.barh(y, vals, color=BAD, height=0.42)
    ax.errorbar(vals, y, xerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)],
                fmt="none", ecolor=INK, capsize=5, lw=1.5)
    for i, v in enumerate(vals):
        ax.text(his[i] + 0.012, i, f"{v:.3f}", va="center", fontsize=12, fontweight="bold")
    ax.axvline(limit, color=GOOD, lw=2.4)
    ax.text(limit - 0.012, -0.72, f"Agreed limit {limit:.2f}", ha="right", va="center",
            fontsize=12, color=GOOD, fontweight="bold")
    ax.set_ylim(len(keys) - 0.45, -0.95)
    ax.set_yticks(y, [names[k] for k in keys], fontsize=12)
    ax.set_xlim(0, max(his) * 1.2)
    ax.set_xticks([])
    ax.set_xlabel("Gap between the best-served and worst-served group")
    _save(fig, "fairness_gaps")


def flag_by_format() -> None:
    """How often the stockout flag fires, by store format."""
    f = json.loads((REP / "fairness_metrics.json").read_text())
    bg = pd.DataFrame(f["classification_fairness"]["type"]["by_group"]).sort_values("group")
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    cols = [BAD if v > 0.5 else INK for v in bg.selection_rate]
    ax.bar(bg.group.astype(str), bg.selection_rate * 100, color=cols, width=0.52)
    for x, v in zip(range(len(bg)), bg.selection_rate):
        label = "every day" if v > 0.99 else f"{v * 100:.1f}%"
        ax.text(x, v * 100 + 2.6, label, ha="center", fontsize=12, fontweight="bold",
                color=BAD if v > 0.5 else INK)
    ax.axhline(4.12, color=GREY, ls="--", lw=1.6)
    ax.text(4.42, 7.5, "days that were genuinely stockouts, 4.1%", ha="right",
            fontsize=10.5, color="#4a5f6b")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Share of days the flag fires")
    ax.set_xlabel("Store format, A largest to E smallest")
    _save(fig, "flag_by_format")


def drivers() -> None:
    """Top drivers of the forecast, in words a planner would use."""
    s = pd.read_csv(REP / "shap_global_importance.csv").head(7)
    plain = {"dayofweek": "Which day of the week", "lag_30": "Sales a month ago, same weekday",
             "lag_23": "Sales three weeks ago, same weekday", "lag_17": "Sales seventeen days ago",
             "lag_16": "Sales sixteen days ago", "type_A": "Store format",
             "dcoilwtico": "National oil price", "onpromotion": "Items on promotion",
             "roll_mean_28": "Four-week average", "roll_std_28": "How erratic the line is",
             "cluster": "Store cluster", "is_holiday": "Holiday", "is_weekend": "Weekend"}
    col = s.columns[0]
    val = s.columns[1]
    labels = [plain.get(f, f) for f in s[col]]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    y = np.arange(len(s))[::-1]
    cols = [WARN if "format" in l else INK for l in labels]
    ax.barh(y, s[val], color=cols, height=0.56)
    ax.set_yticks(y, labels, fontsize=12)
    ax.set_xticks([])
    ax.set_xlabel("How much it moves the forecast, on average")
    ax.text(0.98, 0.06, "Store format shown in amber: the model uses the kind of store\n"
                        "to set the level, and that is where it performs unevenly",
            transform=ax.transAxes, ha="right", fontsize=10.5, color=WARN)
    _save(fig, "drivers")


def mitigation_tradeoff() -> None:
    """What correcting the flag's inequality costs in usefulness."""
    f = json.loads((REP / "fairness_metrics.json").read_text())["mitigation"]
    labels = ["Gap in warning rates\nbetween formats", "Real stockouts\ncaught",
              "Overall usefulness\nof the flag"]
    before = [f["before"]["equalized_odds_difference"], f["before"]["recall"], f["before"]["f1"]]
    after = [f["after"]["equalized_odds_difference"], f["after"]["recall"], f["after"]["f1"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    ax.bar(x - 0.19, before, 0.36, label="Before correction", color=GREY)
    ax.bar(x + 0.19, after, 0.36, label="After correction", color=GOOD)
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - 0.19, b + 0.022, f"{b:.2f}", ha="center", fontsize=11)
        ax.text(i + 0.19, a + 0.022, f"{a:.2f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=11.5)
    ax.set_yticks([])
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    ax.text(0.5, 0.92, "Fairer on the left, and half as useful on the right",
            transform=ax.transAxes, ha="center", fontsize=11.5, color=BAD, fontweight="bold")
    _save(fig, "mitigation")


if __name__ == "__main__":
    print("writing slide figures")
    accuracy_headline()
    metric_flip()
    fairness_gaps()
    flag_by_format()
    drivers()
    mitigation_tradeoff()
