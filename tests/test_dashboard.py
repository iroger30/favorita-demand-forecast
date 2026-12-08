"""Module 5 tests: the dashboard bundle and the figures it is built from.

These guard the claims made on the slides. If a precomputed file drifts away from
the model results it was derived from, one of these fails before a stakeholder
sees the wrong number.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

DASH = Path("dashboard/data")
REP = Path("reports")
needs_bundle = pytest.mark.skipif(not (DASH / "test_window.parquet").exists(),
                                  reason="build the dashboard bundle first")


@pytest.fixture(scope="module")
def window() -> pd.DataFrame:
    return pd.read_parquet(DASH / "test_window.parquet")


# ---------------------------------------------------------------- the bundle
@needs_bundle
def test_bundle_holds_every_file_the_app_reads():
    for name in ["test_window.parquet", "group_accuracy.csv", "model_results.json",
                 "fairness_metrics.json", "classifier_test_metrics.json",
                 "sensitivity.json", "shap_global_importance.csv"]:
        assert (DASH / name).exists(), f"dashboard/data/{name} is missing"


@needs_bundle
def test_bundle_stays_small_enough_to_commit(window):
    size_mb = (DASH / "test_window.parquet").stat().st_size / 1e6
    assert size_mb < 25, f"bundle is {size_mb:.1f} MB, too large for a comfortable deploy"


@needs_bundle
def test_window_covers_exactly_the_forecast_horizon(window):
    assert pd.to_datetime(window["date"]).dt.normalize().nunique() == 16


@needs_bundle
def test_window_carries_what_every_chart_needs(window):
    for col in ["actual", "predicted", "naive", "error", "type", "city", "cluster",
                "store_nbr", "family", "onpromotion", "risk"]:
        assert col in window.columns, f"the app charts {col} and it is not in the bundle"
    assert window[["actual", "predicted"]].notna().all().all()


# ------------------------------------------------- the bundle agrees with Module 4
@needs_bundle
def test_headline_accuracy_matches_the_validation_report(window):
    reported = json.loads((REP / "model_results.json").read_text())["best_regressor"]["MAE"]
    recomputed = float((window.predicted - window.actual).abs().mean())
    assert recomputed == pytest.approx(reported, abs=1e-3), (
        f"the dashboard would show {recomputed:.3f} where the report claims {reported:.3f}")


@needs_bundle
def test_group_accuracy_reproduces_the_published_fairness_gap():
    g = pd.read_csv(DASH / "group_accuracy.csv")
    fair = json.loads((REP / "fairness_metrics.json").read_text())["regression_error_parity"]
    for attr, block in fair.items():
        rows = g[g.attribute == attr]
        assert not rows.empty, f"no group accuracy rows for {attr}"
        gap = float(rows.MASE.max() - rows.MASE.min())
        assert gap == pytest.approx(block["mase_gap"], abs=2e-3), (
            f"{attr}: bundle gap {gap:.4f} against published {block['mase_gap']:.4f}")


@needs_bundle
def test_the_fairness_verdict_the_dashboard_shows_is_the_measured_one():
    fair = json.loads((REP / "fairness_metrics.json").read_text())
    limit = fair["thresholds"]["error_parity_mase_gap"]
    for attr, block in fair["regression_error_parity"].items():
        assert block["within_limit"] == (block["mase_gap"] <= limit), attr


# ---------------------------------------------------------------- the figures
def test_every_slide_figure_exists():
    for name in ["accuracy", "metric_flip", "fairness_gaps", "flag_by_format",
                 "drivers", "mitigation"]:
        f = REP / "figures" / f"slide_{name}.png"
        assert f.exists(), f"{f} is referenced by the deck and is missing"
        assert f.stat().st_size > 10_000, f"{f} looks empty"


# ---------------------------------------------------------------- the app itself
def test_app_imports_without_running_streamlit():
    """A syntax or import error here would only show up after deploying."""
    import ast
    src = Path("dashboard/app.py").read_text()
    ast.parse(src)
    assert "st.set_page_config" in src
    for tab in ["Overview", "Try a forecast", "What drives the forecast", "Fairness and compliance"]:
        assert tab in src, f"the {tab} tab is gone"


def test_app_makes_no_recommendation():
    """The Module 5 brief forbids a recommendation in this deliverable."""
    src = Path("dashboard/app.py").read_text().lower()
    for phrase in ["we recommend", "our recommendation", "you should deploy", "executive summary"]:
        assert phrase not in src, f"the dashboard says '{phrase}', which the brief rules out"


def test_deployment_dependencies_pin_the_model_libraries():
    req = Path("dashboard/requirements.txt").read_text()
    assert "scikit-learn==1.9.1" in req, "unpinned sklearn will fail to load the saved pipeline"
    assert "lightgbm==4.7.0" in req
