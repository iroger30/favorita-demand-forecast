# Favorita demand forecasting and replenishment

**BAN6800 Business Analytics Capstone, Nexford University. Jean Jacques Roger Ikuzwe.**
Modules 1 to 4: vision, project plan, data pipeline, and predictive model development
and validation.

Sixteen-day sales forecasts with calibrated uncertainty for 54 stores and 33 product
families, converted into recommended order quantities through the newsvendor critical
ratio. Academic project on public Kaggle data. Corporación Favorita did not commission it.

---

## For the reviewer: start here

Nothing needs to be installed or run to review this work. Every link below opens in the
browser.

**The result in one line.** The demand forecaster scores MASE 0.399 against a target of
0.90, and fails the Module 1 fairness limit of 0.15 on all three store groupings. It is
registered but blocked from release.

| What you want to see | Open this |
|---|---|
| How the models were built and tuned | [`src/models/train.py`](src/models/train.py) |
| The explainability work, with charts and outputs already rendered | [`notebooks/04_shap_analysis.ipynb`](notebooks/04_shap_analysis.ipynb) |
| The fairness assessment and the mitigation attempt | [`src/fairness/assess.py`](src/fairness/assess.py) |
| Every number quoted in the written reports | [`reports/model_results.json`](reports/model_results.json), [`reports/fairness_metrics.json`](reports/fairness_metrics.json) |
| The model card | [`model_card.md`](model_card.md) |
| The prediction service | [`api/main.py`](api/main.py) |
| Proof the service runs, with real requests and responses | [`reports/evidence/api_smoke_test.txt`](reports/evidence/api_smoke_test.txt) |
| MLflow experiment tracking | [`reports/evidence/mlflow_runs.png`](reports/evidence/mlflow_runs.png) |
| The model registry, with the release block recorded on the artefact | [`reports/evidence/mlflow_model_version.png`](reports/evidence/mlflow_model_version.png) |
| The data pipeline from Module 3 | [`pipelines/favorita_flow.py`](pipelines/favorita_flow.py) |
| The ethical commitments the work is held to | [`CHARTER.md`](CHARTER.md) |

The written reports for Module 4, the Model Validation Report and the Fairness Metrics
Report, are submitted separately through the course.

### Model selection

![Regression candidates against the Module 1 accuracy target](reports/figures/model_comparison.png)

Eight candidate configurations across three model families, tuned on rolling-origin
windows and scored once on the held-out sixteen days. LightGBM was selected, though its
confidence interval overlaps the random forest's, so the choice rests on retraining cost
and stability rather than on the headline.

### The finding that blocks release

![Error parity by store type and the gap against the Module 1 limit](reports/figures/fairness.png)

Absolute error falls as stores get smaller. Scaled error rises. The model helps the
smallest stores least, the gap is 0.216 against a limit of 0.15, and the bootstrap
interval excludes the limit, so the failure is real rather than sampling noise. The
stockout classifier is worse: it flags every day in the two smallest store formats and
almost no day in type C.

### What the model learned

![Global SHAP feature importance](reports/figures/shap_bar.png)

Day of week outranks every lag. Store type sits in the top six, which is the same
attribute along which the model later fails error parity.

---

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

## The stakeholder dashboard (Module 5)

A Streamlit application that presents the Module 4 findings to a non-technical audience:
headline accuracy, a what-if forecast anyone can change, what drives the forecast in plain
language, and a fairness and compliance panel measured against the Module 1 limits.

| Artefact | Path |
|---|---|
| Dashboard application | [`dashboard/app.py`](dashboard/app.py) |
| Precomputed data bundle it reads | [`dashboard/data/`](dashboard/data/test_window.parquet) |
| Dependencies for Streamlit Cloud | [`dashboard/requirements.txt`](dashboard/requirements.txt) |
| Business charts used in the deck | [`src/models/slide_figures.py`](src/models/slide_figures.py) |
| API demonstration script | [`scripts/api_demo.py`](scripts/api_demo.py) |
| Transcript of a real API run | [`reports/evidence/api_demo_output.txt`](reports/evidence/api_demo_output.txt) |

```bash
streamlit run dashboard/app.py          # local
python -m src.models.slide_figures      # regenerate the deck charts
python scripts/api_demo.py              # with the service running on port 8000
```

To deploy: push to GitHub, then on share.streamlit.io create an app from this repository
with main file path `dashboard/app.py`. The data bundle under `dashboard/data/` is
committed so the app starts without running the pipeline first.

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
