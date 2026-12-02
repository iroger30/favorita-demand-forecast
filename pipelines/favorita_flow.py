"""Prefect orchestration DAG for the Favorita pipeline.

    data sources -> ingest -> validate (gate 1, raw) -> anonymise -> clean
                 -> transform -> integrate -> validate (gate 2, clean) -> bias check -> publish

Three design choices matter. Validation runs twice: gate 1 reports what is wrong with the
raw file and gate 2 blocks the run if cleaning did not fix it. The anonymisation step sits
between ingest and transform, so personal data never reaches the analytics zone. And every
task writes an audit line, so any published order can be traced back to the exact table
that produced it.

    prefect server start            # optional UI
    python -m pipelines.favorita_flow --source data/sample
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import pandas as pd
from prefect import flow, task, get_run_logger

from src.ingest.load_raw import ingest as _ingest
from src.ingest.validate import run as _validate
from src.features.build import build as _build
from src.monitor.bias import run as _bias
from src.privacy.anonymise import anonymise, scan
from src.privacy.audit import record


@task(name="ingest", retries=2, retry_delay_seconds=10)
def t_ingest(source: str, interim: str) -> int:
    df = _ingest(Path(source), Path(interim))
    return len(df)


@task(name="validate_raw", retries=0)
def t_validate_raw(interim: str, out: str, strict: bool = False) -> dict:
    """Gate 1. Reports what is wrong with the file as delivered."""
    s = _validate(Path(interim), Path(out), stage="raw")["summary"]
    if strict and s["failed"]:
        raise ValueError(f"{s['failed']} expectation(s) failed on the raw file.")
    return s


@task(name="validate_clean", retries=0)
def t_validate_clean(interim: str, processed: str, out: str, strict: bool = True) -> dict:
    """Gate 2. Must pass, or the cleaning did not do its job and nothing downstream runs."""
    s = _validate(Path(interim), Path(out), stage="clean", processed=Path(processed))["summary"]
    if strict and s["failed"]:
        raise ValueError(f"{s['failed']} expectation(s) still fail after cleaning. "
                         "The run stops here rather than publish a table nobody checked.")
    return s


@task(name="anonymise_override_log")
def t_anonymise(raw: str, dest: str) -> dict:
    p = Path(raw)
    if not p.exists():
        return {"skipped": True, "reason": f"{raw} not present"}
    df = pd.read_csv(p)
    found = scan(df)
    record("pii_scan", "override_log", df, personal=True, identifiers=list(found))
    clean = anonymise(df)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(dest, index=False)
    record("anonymise", "override_log", clean, removed=list(found))
    return {"identifiers_found": found, "columns_removed": len(found), "rows": len(clean)}


@task(name="transform_and_integrate", retries=1)
def t_features(interim: str, processed: str) -> int:
    return len(_build(Path(interim), Path(processed)))


@task(name="bias_check")
def t_bias(processed: str, out: str, strict: bool = False) -> dict:
    res = _bias(Path(processed), Path(out))
    if strict and not res["summary"]["overall_pass"]:
        raise ValueError("Representation bias exceeds the threshold.")
    return res["summary"]


@task(name="publish_analysis_table")
def t_publish(processed: str, out: str) -> str:
    d = pd.read_parquet(Path(processed) / "features.parquet")
    cols = ["date", "store_nbr", "family", "city", "state", "type", "cluster", "sales",
            "onpromotion", "is_holiday", "is_payday", "is_weekend", "dcoilwtico",
            "lag_16", "roll_mean_28", "roll_std_28", "stockout_suspected",
            "structural_zero", "forecast_origin", "source_date"]
    table = d[[c for c in cols if c in d.columns]]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    record("publish", "analysis_table", table, destination=out)
    return out


@flow(name="favorita-demand-pipeline", log_prints=True)
def favorita_pipeline(source: str = "data/sample", interim: str = "data/interim",
                      processed: str = "data/processed", reports: str = "reports/validation",
                      strict_validation: bool = True, strict_bias: bool = False) -> dict:
    log = get_run_logger()
    rows = t_ingest(source, interim)
    log.info(f"ingested {rows:,} sales rows")
    gate1 = t_validate_raw(interim, reports, strict=False)
    log.info(f"gate 1 on the raw file: {gate1['passed']} passed, {gate1['failed']} failed")
    privacy = t_anonymise("governance/override_log_raw.csv", "governance/override_log.csv")
    feats = t_features(interim, processed, wait_for=[gate1, privacy])
    gate2 = t_validate_clean(interim, processed, reports, strict=strict_validation)
    bias = t_bias(processed, reports, strict_bias, wait_for=[gate2])
    out = t_publish(processed, "data/processed/analysis_table.parquet")
    return {"rows_ingested": rows, "validation_raw": gate1, "validation_clean": gate2,
            "privacy": privacy, "feature_rows": feats, "bias": bias, "analysis_table": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/sample")
    ap.add_argument("--no-strict", action="store_true",
                    help="continue past failed expectations (for the demo run only)")
    a = ap.parse_args()
    os.environ.setdefault("ANON_SALT", "set-me-in-the-secret-manager")
    print(json.dumps(favorita_pipeline(source=a.source, strict_validation=not a.no_strict),
                     indent=2, default=str))
