#!/usr/bin/env bash
# Creates the sprint tickets from Table 4 as GitHub issues, then you drag them
# into the project board columns. Requires the GitHub CLI, authenticated.
#   gh auth login
#   bash scripts_create_issues.sh <owner>/<repo>
set -euo pipefail
REPO="${1:?usage: bash scripts_create_issues.sh owner/repo}"
for s in 1 2 3 4 5 6; do gh label create "sprint-$s" --repo "$REPO" --color BFD4F2 --force >/dev/null; done
add () { gh issue create --repo "$REPO" --title "$1" --body "Acceptance criterion: $2" --label "$3"; }
add "BAN-01 Initialise repository to the Module 1 structure" "Directory tree matches Module 1 Figure 1; README and CHARTER present" sprint-1
add "BAN-02 Build environment and ingest" "environment.yml reproduces the environment; all six files land in the raw zone as Parquet" sprint-1
add "BAN-03 Data dictionary and validation suite" "Schema, date range and key tests pass; failures block the pipeline" sprint-1
add "BAN-04 STL and autocorrelation by family" "Seasonality and trend documented for a sample of 30 series" sprint-2
add "BAN-05 Zero-run test" "Suspected stockout days flagged; share reported by store type" sprint-2
add "BAN-06 Promotion and payday effect sizes" "Coefficients with 95% confidence intervals, not p-values alone" sprint-2
add "BAN-07 Rolling-origin backtest harness" "Six folds; MASE and RMSLE computed per series and per store group" sprint-3
add "BAN-08 Seasonal naive, ETS and ARIMA baselines" "Baseline MASE recorded as the reference for every later claim" sprint-3
add "BAN-09 Feature build with leakage guards" "No feature uses information dated after the forecast origin; test proves it" sprint-4
add "BAN-10 LightGBM and Diebold-Mariano comparison" "Improvement claimed only after false discovery rate control" sprint-4
add "BAN-11 MinT reconciliation and interval calibration" "Store totals reconcile to national; coverage within 75 to 85 per cent" sprint-5
add "BAN-12 Newsvendor optimiser and fairness report" "Order quantities produced; MASE gap across store types reported with CI" sprint-5
add "BAN-13 Streamlit dashboard and override log" "Five metrics; every override stored with its reason" sprint-6
add "BAN-14 Drift and fairness monitoring" "Evidently alerts configured; retrain and rollback rule documented" sprint-6
add "BAN-15 Model card, datasheet and handover" "Approved by the Data and AI Review Board before release" sprint-6
echo "Done. Open the repo, create a Projects board with columns Backlog / Sprint 1-6 / In progress / Done, and add these issues."
