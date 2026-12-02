# Favorita demand forecasting and replenishment

Sixteen-day sales forecasts with calibrated uncertainty for 54 stores and 33 product
families, converted into recommended order quantities through the newsvendor critical
ratio. Academic project on public Kaggle data. Corporación Favorita did not commission it.

## Why this exists
Ordering runs on a rule that copies recent sales, so it carries no view of promotions,
holidays, paydays or its own uncertainty. Too large an order becomes perishable waste.
Too small an order empties the shelf. A monthly sales report shows neither.

## Goals (Module 1, Table 1)
| Goal | Measure | Target |
|---|---|---|
| Beat a naive forecast | MASE on rolling-origin folds | below 0.90 |
| Lower large misses | RMSLE | at least 10% lower |
| Honest ranges | share of actuals inside the 80% interval | 75 to 85% |
| Better orders | simulated newsvendor cost | at least 10% lower |
| Fair performance | MASE gap between best and worst store type | no wider than 0.15 |
| Usable output | metrics on the planner dashboard | five or fewer |

## Quick start

```bash
conda env create -f environment.yml
conda activate favorita-demand-forecast
export ANON_SALT="$(openssl rand -hex 16)"      # never commit this

# option A: the real competition files
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
unzip -o data/raw/*.zip -d data/raw
python -m pipelines.favorita_flow --source data/raw

# option B: a Favorita-shaped sample, for CI and for a machine with no Kaggle key
python scripts/make_sample.py --days 120 --out data/sample
python -m pipelines.favorita_flow --source data/sample

pytest tests/ -q
python scripts/build_data_docs.py                # Great Expectations Data Docs
```

Then the models (Module 4):

```bash
python -m src.models.train            # 22 candidate runs, logged and registered in MLflow
python -m src.explain.shap_analysis   # global and local SHAP, LIME cross-check
python -m src.explain.counterfactual  # actionable counterfactuals on the promotion count
python -m src.fairness.assess         # error parity, demographic parity, equalised odds, mitigation
python -m src.models.sensitivity      # five input-fault scenarios
python -m src.models.figures          # every figure used in the validation report

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
uvicorn api.main:app --reload --port 8000
curl -s localhost:8000/health
```

In Docker:

```bash
docker build -t favorita-pipeline .
docker run --rm -e ANON_SALT="$ANON_SALT" \
  -v "$PWD/data":/app/data -v "$PWD/reports":/app/reports -v "$PWD/logs":/app/logs \
  favorita-pipeline --source data/raw
```

## The pipeline

    sources -> ingest -> validate (gate 1) -> anonymise -> clean -> transform
            -> integrate -> validate (gate 2) -> bias check -> publish

Validation runs twice on purpose. Gate 1 reports what is wrong with the file as delivered
and lets the run continue. Gate 2 must pass, or nothing is published. One gate would force
a choice between blocking on known faults and never checking that cleaning worked.

| Artefact | Path |
|---|---|
| Orchestration DAG | `pipelines/favorita_flow.py` |
| Great Expectations suite | `src/ingest/validate.py` |
| Cleaning, transformation, integration | `src/features/build.py` |
| PII scan, pseudonymisation, gate | `src/privacy/anonymise.py` |
| Privacy audit logging | `src/privacy/audit.py` |
| Representation bias suite | `src/monitor/bias.py` |
| Unit and leakage tests | `tests/` |
| Container | `Dockerfile` |
| Governance framework | `governance/data_governance.md` |
| Anonymisation plan | `governance/anonymisation_plan.md` |

## The models (Module 4)

Two models, because the business need and the fairness brief are not the same thing. The
regressor forecasts demand. The classifier turns that into a binary stockout-risk flag, which
is what demographic parity and equalised odds need in order to mean anything here.

| Artefact | Path |
|---|---|
| Modelling dataset, time-aware split, rolling-origin folds | `src/models/dataset.py` |
| MASE, bootstrap intervals, metric helpers | `src/models/metrics.py` |
| Training, tuning, MLflow tracking and registration | `src/models/train.py` |
| SHAP global and local, LIME cross-check | `src/explain/shap_analysis.py` |
| Counterfactuals on actionable features | `src/explain/counterfactual.py` |
| Error parity, Fairlearn metrics, ThresholdOptimizer mitigation | `src/fairness/assess.py` |
| Input-fault sensitivity | `src/models/sensitivity.py` |
| Prediction service | `api/main.py` |
| SHAP notebook | `notebooks/04_shap_analysis.ipynb` |
| Serialised models | `models/*.joblib` |
| Model card | `model_card.md` |
| Results, used by every figure and document | `reports/*.json` |
| Evidence: API transcript, OpenAPI schema, MLflow screenshots | `reports/evidence/` |
| MLflow tracking store, so the runs can be reopened | `mlflow.db` |

The tracking store is committed so a reviewer can open `mlflow ui --backend-store-uri sqlite:///mlflow.db`
and see all thirty-one runs with their parameters and metrics. The logged model artefacts live in
`mlruns/`, which is not committed; rerun `python -m src.models.train` to regenerate them.

Headline: MASE 0.399 against a seasonal naive baseline, well inside the 0.90 target, and an
error parity gap of 0.216 across store types, well outside the 0.15 limit. Both models are
registered with the alias `candidate` and tagged `release_blocked=true`. Rule 3 below is the
reason, and it is not waived.

## Layout
    api/         FastAPI prediction service
    data/        raw (read only), interim, processed (DVC tracked)
    models/      serialised pipelines (.joblib)
    notebooks/   01_eda, 02_stl_acf, 03_backtest, 04_shap_analysis
    src/         ingest, features, models, explain, fairness, prescribe, monitor, privacy
    tests/       unit and data validation tests
    pipelines/   Prefect flows and configuration
    reports/     results (json), figures, evidence, fairness report
    governance/  risk register, override log, Review Board records

## Rules that do not bend
1. No feature may use information dated after the forecast origin. `tests/test_leakage.py` enforces it.
2. Every accuracy metric is reported by store type, cluster and city, not only in total.
3. A model with a MASE gap wider than 0.15 across store types does not ship, whatever its average accuracy.
4. No order is released without planner review, and every override is logged with its reason.
5. No personal data reaches the analytics zone. `assert_no_pii` raises rather than warns.
6. `ANON_SALT` is supplied at run time from the secret manager and never committed.

## Documents
`CHARTER.md` (Ethical AI Charter), `datasheet.md`, `model_card.md`, `reports/fairness_report.md`.

`data/` is not committed. The quick start above regenerates `data/processed/` in one command, and
`tests/` skips the tests that need it until you do. Every number quoted in the Module 4 documents
comes from a file in `reports/`, and `tests/test_models.py` checks that the serialised model still
reproduces the headline it claims.
