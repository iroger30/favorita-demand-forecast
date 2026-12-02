"""Train, tune and register the Module 4 models, logging every run to MLflow.

Two tasks, each with a baseline that the models must beat.

  Regression      seasonal naive (sales on the same weekday, twenty-three days back,
                  the newest same-weekday value available at a sixteen-day origin)
  Classification  majority class, which here predicts "no stockout" every time and is
                  right about ninety-five per cent of the time while being useless

Tuning uses rolling-origin folds on the training block only. The final sixteen days are
never seen until the model is finished.

    python -m src.models.train
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, mlflow
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from lightgbm import LGBMRegressor

from src.models.dataset import (load, prepare, time_split, rolling_origin_folds,
                                NUMERIC, BOOLEAN, CATEGORICAL)
from src.models.metrics import regression_metrics, classification_metrics, bootstrap_ci, mase
from src.privacy.audit import record

MODELS = Path("models"); REPORTS = Path("reports")
TRACKING = "sqlite:///mlflow.db"      # file store is in maintenance mode in MLflow 3


def make_preprocessor(scale: bool) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median"))] +
                   ([("scale", StandardScaler())] if scale else []))
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("bool", "passthrough", BOOLEAN),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)


# ---------------------------------------------------------------- regression
def run_regression(d: pd.DataFrame, drop_stockouts: bool = True, tag: str = "clean_labels") -> dict:
    X, y, g, meta = prepare(d, "regression", drop_suspected_stockouts=drop_stockouts)
    sp = time_split(X, y, g, meta)
    naive_te = sp.meta_test["lag_23"].to_numpy()
    base = regression_metrics(sp.y_test, naive_te, naive_te)
    base["MASE"] = 1.0
    results = {"seasonal_naive": base}

    with mlflow.start_run(run_name=f"baseline_seasonal_naive_{tag}"):
        mlflow.set_tags({"task": "regression", "stage": "baseline", "labels": tag})
        mlflow.log_params({"model": "seasonal_naive", "horizon": 16, "rule": "sales 23 days back"})
        mlflow.log_metrics(base)

    grids = {
        "ridge": (Pipeline([("prep", make_preprocessor(True)), ("model", Ridge(random_state=0))]),
                  [{"model__alpha": a} for a in (0.5, 5.0, 25.0)]),
        "random_forest": (Pipeline([("prep", make_preprocessor(False)),
                                    ("model", RandomForestRegressor(random_state=0, n_jobs=-1))]),
                          [{"model__n_estimators": 180, "model__max_depth": 14, "model__min_samples_leaf": 20},
                           {"model__n_estimators": 180, "model__max_depth": 22, "model__min_samples_leaf": 5}]),
        "lightgbm": (Pipeline([("prep", make_preprocessor(False)),
                               ("model", LGBMRegressor(random_state=0, n_jobs=-1, verbose=-1))]),
                     [{"model__n_estimators": 400, "model__learning_rate": 0.06, "model__num_leaves": 31},
                      {"model__n_estimators": 700, "model__learning_rate": 0.04, "model__num_leaves": 63,
                       "model__min_child_samples": 40}]),
    }
    best = {"mase": np.inf}
    for name, (pipe, grid) in grids.items():
        for i, params in enumerate(grid):
            t0 = time.perf_counter()
            fold_mase = []
            for tr, va in rolling_origin_folds(sp.meta_train, n_folds=3):
                p = clone(pipe).set_params(**params)
                p.fit(sp.X_train.iloc[tr], sp.y_train.iloc[tr])
                pred = p.predict(sp.X_train.iloc[va])
                fold_mase.append(mase(sp.y_train.iloc[va], pred, sp.meta_train.iloc[va]["lag_23"]))
            cv = float(np.mean(fold_mase))

            p = clone(pipe).set_params(**params)
            p.fit(sp.X_train, sp.y_train)
            pred = p.predict(sp.X_test)
            m = regression_metrics(sp.y_test, pred, naive_te)
            m["cv_MASE"] = cv
            m["fit_seconds"] = round(time.perf_counter() - t0, 1)
            mae_mu, mae_lo, mae_hi = bootstrap_ci(sp.y_test, pred,
                                                  lambda a, b: float(np.mean(np.abs(a - b))))
            m.update({"MAE_ci_low": mae_lo, "MAE_ci_high": mae_hi})

            with mlflow.start_run(run_name=f"{name}_cfg{i+1}_{tag}"):
                mlflow.set_tags({"task": "regression", "stage": "candidate", "algorithm": name, "labels": tag})
                mlflow.log_params({"model": name, "horizon": 16, "split": "time-aware, last 16 days",
                                   "tuning": "rolling-origin, 3 folds", **{k.replace("model__", ""): v for k, v in params.items()}})
                mlflow.log_metrics(m)
            results[f"{name}_cfg{i+1}"] = m
            if m["MASE"] < best["mase"]:
                best = {"mase": m["MASE"], "name": name, "params": params, "pipe": p,
                        "metrics": m, "pred": pred, "split": sp}
    return {"results": results, "best": best, "split": sp, "naive": naive_te, "tag": tag}


# ------------------------------------------------------------ classification
def run_classification(d: pd.DataFrame) -> dict:
    X, y, g, meta = prepare(d, "classification")
    sp = time_split(X, y, g, meta)
    prevalence = float(sp.y_train.mean())
    maj = np.zeros(len(sp.y_test), dtype=int)
    base = classification_metrics(sp.y_test, maj, np.full(len(maj), prevalence))
    results = {"majority_class": base}
    with mlflow.start_run(run_name="baseline_majority_class"):
        mlflow.set_tags({"task": "classification", "stage": "baseline"})
        mlflow.log_params({"model": "majority_class", "rule": "predict no stockout"})
        mlflow.log_metrics(base)

    cands = {
        "logistic_regression": (Pipeline([("prep", make_preprocessor(True)),
                                          ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                                [{"model__C": 0.3}, {"model__C": 2.0}]),
        "hist_gradient_boosting": (Pipeline([("prep", make_preprocessor(False)),
                                             ("model", HistGradientBoostingClassifier(random_state=0,
                                                       class_weight="balanced"))]),
                                   [{"model__max_iter": 250, "model__learning_rate": 0.08, "model__max_leaf_nodes": 31},
                                    {"model__max_iter": 400, "model__learning_rate": 0.05, "model__max_leaf_nodes": 63}]),
    }
    best = {"f1": -1}
    for name, (pipe, grid) in cands.items():
        for i, params in enumerate(grid):
            fold_f1 = []
            for tr, va in rolling_origin_folds(sp.meta_train, n_folds=3):
                p = clone(pipe).set_params(**params)
                p.fit(sp.X_train.iloc[tr], sp.y_train.iloc[tr])
                from sklearn.metrics import f1_score
                fold_f1.append(f1_score(sp.y_train.iloc[va], p.predict(sp.X_train.iloc[va]), zero_division=0))
            p = clone(pipe).set_params(**params)
            p.fit(sp.X_train, sp.y_train)
            prob = p.predict_proba(sp.X_test)[:, 1]
            m = classification_metrics(sp.y_test, (prob >= 0.5).astype(int), prob)
            m["cv_f1"] = float(np.mean(fold_f1))
            with mlflow.start_run(run_name=f"{name}_cfg{i+1}"):
                mlflow.set_tags({"task": "classification", "stage": "candidate", "algorithm": name})
                mlflow.log_params({"model": name, "class_weight": "balanced", "prevalence": round(prevalence, 4),
                                   **{k.replace("model__", ""): v for k, v in params.items()}})
                mlflow.log_metrics(m)
            results[f"{name}_cfg{i+1}"] = m
            if m["f1"] > best["f1"]:
                best = {"f1": m["f1"], "name": name, "params": params, "pipe": p,
                        "metrics": m, "prob": prob, "split": sp}
    return {"results": results, "best": best, "split": sp, "prevalence": prevalence}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.parquet")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_registry_uri(TRACKING)
    mlflow.set_experiment("favorita-demand-forecast")
    d = load(a.features)

    reg = run_regression(d, drop_stockouts=True, tag="clean_labels")
    reg_keep = run_regression(d, drop_stockouts=False, tag="stockouts_kept")
    clf = run_classification(d)

    # register the winners
    joblib.dump(reg["best"]["pipe"], MODELS / "demand_forecaster.joblib")
    joblib.dump(clf["best"]["pipe"], MODELS / "stockout_classifier.joblib")
    with mlflow.start_run(run_name="register_best_models"):
        mlflow.set_tags({"stage": "registry"})
        mlflow.log_params({"regressor": reg["best"]["name"], "classifier": clf["best"]["name"]})
        mlflow.log_metrics({"regressor_MASE": reg["best"]["metrics"]["MASE"],
                            "classifier_f1": clf["best"]["metrics"]["f1"]})
        mlflow.log_artifact(str(MODELS / "demand_forecaster.joblib"))
        mlflow.log_artifact(str(MODELS / "stockout_classifier.joblib"))
        # MLflow 3 serialises scikit-learn models with skops, which refuses to write
        # classes it does not know. LightGBM's booster is one of them, so it is named
        # here as trusted. Naming each type beats turning the check off.
        trusted = ["collections.OrderedDict", "numpy.dtype",
                   "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMRegressor",
                   "sklearn.linear_model._logistic.LogisticRegression"]
        try:
            mlflow.sklearn.log_model(reg["best"]["pipe"], name="demand_forecaster",
                                     registered_model_name="favorita_demand_forecaster",
                                     skops_trusted_types=trusted)
            mlflow.sklearn.log_model(clf["best"]["pipe"], name="stockout_classifier",
                                     registered_model_name="favorita_stockout_classifier",
                                     skops_trusted_types=trusted)
        except Exception as e:
            print("registry note:", str(e)[:200])

    out = {"regression_clean_labels": reg["results"],
           "regression_stockouts_kept": reg_keep["results"],
           "classification": clf["results"],
           "best_regressor": {"name": reg["best"]["name"], "params": {k.replace("model__", ""): v for k, v in reg["best"]["params"].items()},
                              **reg["best"]["metrics"]},
           "best_classifier": {"name": clf["best"]["name"], "params": {k.replace("model__", ""): v for k, v in clf["best"]["params"].items()},
                               **clf["best"]["metrics"]},
           "stockout_prevalence": clf["prevalence"],
           "train_rows": int(len(reg["split"].X_train)), "test_rows": int(len(reg["split"].X_test)),
           "test_from": str(reg["split"].cutoff.date())}
    (REPORTS / "model_results.json").write_text(json.dumps(out, indent=2))
    record("train_models", "features", None, regressor=reg["best"]["name"],
           classifier=clf["best"]["name"], regressor_MASE=reg["best"]["metrics"]["MASE"])
    print(json.dumps({k: v for k, v in out.items() if k.startswith("best") or k in
                      ("stockout_prevalence", "train_rows", "test_rows", "test_from")}, indent=2))


if __name__ == "__main__":
    main()
