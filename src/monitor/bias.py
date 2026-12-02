"""Stage 6: representation bias.

The question is not whether a model is unfair yet. No model has been trained. It is
whether the training data already carries the inequality Module 1 called the stockout
spiral: the smallest stores lose more observations to suspected stockouts, so their true
demand is under-recorded before any algorithm sees it.

Fairlearn's MetricFrame computes the usable-observation rate by store type, cluster and
city. Demographic parity difference gives the gap between the best and worst group.
A gap wider than the threshold is a data problem to fix, not a modelling problem to tune.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, demographic_parity_difference
from src.privacy.audit import record

THRESHOLD = 0.10          # maximum acceptable gap in usable-observation rate


def usable(df: pd.DataFrame) -> pd.Series:
    """A row is usable if it records demand rather than an absent shelf."""
    return (~df["stockout_suspected"] & ~df["structural_zero"] & df["sales"].notna()).astype(int)


def run(processed: Path, out: Path, threshold: float = THRESHOLD) -> dict:
    d = pd.read_parquet(processed / "features.parquet")
    y = usable(d)
    report, summary = {}, {}
    for attr in ["type", "cluster", "city"]:
        mf = MetricFrame(metrics={"usable_rate": selection_rate, "rows": lambda yt, yp: len(yt)},
                         y_true=y, y_pred=y, sensitive_features=d[attr])
        by = mf.by_group.copy()
        by["share_of_rows"] = by["rows"] / by["rows"].sum()
        gap = float(demographic_parity_difference(y, y, sensitive_features=d[attr]))
        report[attr] = by.reset_index().rename(columns={attr: "group"})
        summary[attr] = {"gap": round(gap, 4), "within_threshold": gap <= threshold,
                         "worst_group": str(by["usable_rate"].idxmin()),
                         "worst_rate": round(float(by["usable_rate"].min()), 4),
                         "best_group": str(by["usable_rate"].idxmax()),
                         "best_rate": round(float(by["usable_rate"].max()), 4),
                         "groups": int(len(by))}
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([v.assign(attribute=k) for k, v in report.items()], ignore_index=True) \
        .to_csv(out / "bias_report.csv", index=False)
    summary["threshold"] = threshold
    summary["overall_pass"] = all(v["within_threshold"] for k, v in summary.items() if isinstance(v, dict))
    (out / "bias_summary.json").write_text(json.dumps(summary, indent=2))
    record("bias_check", "features", d, **{f"gap_{k}": v["gap"] for k, v in summary.items() if isinstance(v, dict)})
    return {"summary": summary, "report": report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="reports/validation")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    res = run(Path(a.processed), Path(a.out))
    print(json.dumps(res["summary"], indent=2))
    for k, v in res["report"].items():
        print(f"\n--- {k} ---\n{v.to_string(index=False)}")
    if a.strict and not res["summary"]["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
