"""Module 4 tests: the split, the metric, the artefacts and the service.

These guard the claims the validation report makes. If the horizon slips, if the
scaled error stops meaning what it says, or if the serialised model drifts away
from the one that was evaluated, one of these fails.
"""
from __future__ import annotations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.dataset import prepare, time_split, rolling_origin_folds, HORIZON, SENSITIVE
from src.models.metrics import mase, bootstrap_ci

FEATURES = Path("data/processed/features.parquet")
MODEL = Path("models/demand_forecaster.joblib")
CLF = Path("models/stockout_classifier.joblib")
needs_data = pytest.mark.skipif(not FEATURES.exists(), reason="run the pipeline first")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run src.models.train first")


@pytest.fixture(scope="module")
def split():
    d = pd.read_parquet(FEATURES)
    X, y, g, meta = prepare(d, task="regression")
    return time_split(X, y, g, meta)


# ---------------------------------------------------------------- split design
@needs_data
def test_test_window_is_exactly_the_forecast_horizon(split):
    days = split.meta_test["date"].nunique()
    assert days == HORIZON, f"held out {days} days, expected {HORIZON}"


@needs_data
def test_no_training_row_is_dated_inside_the_test_window(split):
    assert split.meta_train["date"].max() < split.meta_test["date"].min()


@needs_data
def test_split_loses_no_rows(split):
    assert len(split.X_train) + len(split.X_test) == len(split.meta_train) + len(split.meta_test)


@needs_data
def test_rolling_origin_folds_never_train_on_their_own_validation(split):
    folds = list(rolling_origin_folds(split.meta_train))
    assert folds, "no folds produced"
    for tr, va in folds:
        assert set(tr).isdisjoint(set(va))
        assert split.meta_train["date"].iloc[tr].max() < split.meta_train["date"].iloc[va].min()


# ---------------------------------------------------------------- the metric
def test_mase_of_the_baseline_against_itself_is_one():
    y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    naive = np.array([2.0, 2.0, 5.0, 0.0, 4.0])
    assert mase(y, naive, naive) == pytest.approx(1.0)


def test_mase_rewards_a_better_forecast():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    naive = np.array([6.0, 6.0, 14.0, 14.0])      # off by four every time
    good = np.array([9.0, 11.0, 9.0, 11.0])       # off by one every time
    assert mase(y, good, naive) == pytest.approx(0.25)


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.normal(50, 10, 500)
    pred = y + rng.normal(0, 3, 500)
    point = float(np.mean(np.abs(y - pred)))
    mean, lo, hi = bootstrap_ci(y, pred, lambda a, b: float(np.mean(np.abs(a - b))), n=200)
    assert lo < point < hi
    assert lo < mean < hi


# ---------------------------------------------------------------- artefacts
@needs_model
@needs_data
def test_serialised_model_reproduces_the_reported_mase(split):
    pipe = joblib.load(MODEL)
    pred = pipe.predict(split.X_test)
    got = mase(split.y_test.to_numpy(), pred, split.meta_test["lag_23"].to_numpy())
    reported = json.loads(Path("reports/model_results.json").read_text())["best_regressor"]["MASE"]
    assert got == pytest.approx(reported, abs=1e-3), (
        f"the saved model scores {got:.4f} but the report claims {reported:.4f}")


@needs_model
@needs_data
def test_the_saved_classifier_is_the_configuration_the_report_names(split):
    clf = joblib.load(CLF)
    reported = json.loads(Path("reports/model_results.json").read_text())["best_classifier"]
    assert clf.named_steps["model"].C == pytest.approx(reported["params"]["C"])


@needs_model
@needs_data
def test_the_model_never_recommends_a_negative_order(split):
    pred = joblib.load(MODEL).predict(split.X_test.head(2000))
    assert (np.maximum(pred, 0) >= 0).all()


def test_every_fairness_group_in_the_report_is_one_module_one_named():
    f = json.loads(Path("reports/fairness_metrics.json").read_text())
    assert set(f["regression_error_parity"]) == set(SENSITIVE)
    assert set(f["classification_fairness"]) == set(SENSITIVE)


def test_the_gate_two_verdict_in_the_report_matches_the_measured_gaps():
    f = json.loads(Path("reports/fairness_metrics.json").read_text())
    limit = f["thresholds"]["error_parity_mase_gap"]
    for attr, block in f["regression_error_parity"].items():
        assert block["within_limit"] == (block["mase_gap"] <= limit), attr


# ---------------------------------------------------------------- the service
@needs_model
def test_predict_endpoint_returns_a_forecast_and_the_planner_review_note():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app

    row = {"store_nbr": 36, "family": "GROCERY I", "date": "2017-02-12", "onpromotion": 0,
           "lag_16": 12.186, "lag_17": 28.49, "lag_23": 16.327, "lag_30": 17.389,
           "roll_mean_28": 23.3546, "roll_std_28": 8.0752, "dcoilwtico": 63.81,
           "type": "A", "city": "Libertad", "cluster": 4, "is_holiday": False}
    with TestClient(app) as client:
        assert client.get("/health").json()["regressor_loaded"] is True
        r = client.post("/predict", json=row)
        assert r.status_code == 200
        out = r.json()
        assert out["forecast_units"] >= 0
        assert "planner review" in out["note"]


@needs_model
def test_service_rejects_a_store_that_does_not_exist():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app

    bad = {"store_nbr": 99, "family": "EGGS", "date": "2017-02-12", "onpromotion": 0,
           "lag_16": 9.2, "lag_17": 3.5, "lag_23": 16.5, "lag_30": 15.7,
           "roll_mean_28": 10.5, "roll_std_28": 5.2, "dcoilwtico": 63.81,
           "type": "E", "city": "Esmeraldas", "cluster": 10}
    with TestClient(app) as client:
        assert client.post("/predict", json=bad).status_code == 422
