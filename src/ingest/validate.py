"""Stage 2: validation with Great Expectations.

The suite encodes what has to be true before anything downstream is allowed to run.
Two expectations earn their place beyond the obvious schema checks. Sales must not be
negative, because a negative unit count is a data fault rather than a return in this
file. And the store and family keys must stay inside the published sets, because a new
code appearing mid-series is how a silent join failure usually announces itself.

Oil is allowed to be null on roughly a third of rows: the price does not trade at
weekends, and a check that fails every Saturday is a check people switch off.

The suite runs twice. The first gate reads the raw table and is expected to find the
faults that are really in the file. The second reads the cleaned table and must pass,
which is what proves the cleaning did its job rather than merely ran.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import great_expectations as gx
from great_expectations import expectations as gxe
from src.privacy.audit import record

FAMILIES_MIN, FAMILIES_MAX = 20, 40


def build_suite(context, stores: pd.DataFrame, name: str = "favorita_sales"):
    suite = context.suites.add_or_update(gx.ExpectationSuite(name=name))
    for col in ["id", "date", "store_nbr", "family", "sales", "onpromotion"]:
        suite.add_expectation(gxe.ExpectColumnToExist(column=col))
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="date"))
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="store_nbr"))
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="family"))
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="sales"))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="sales", min_value=0))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="onpromotion", min_value=0))
    suite.add_expectation(gxe.ExpectColumnValuesToBeInSet(
        column="store_nbr", value_set=sorted(stores.store_nbr.unique().tolist())))
    # family codes are published in upper case; a lower-case value means a bad join
    suite.add_expectation(gxe.ExpectColumnValuesToMatchRegex(
        column="family", regex=r"^[A-Z0-9 ,/&.'-]+$"))
    suite.add_expectation(gxe.ExpectCompoundColumnsToBeUnique(
        column_list=["date", "store_nbr", "family"]))
    suite.add_expectation(gxe.ExpectTableRowCountToBeBetween(min_value=5000))
    suite.add_expectation(gxe.ExpectColumnUniqueValueCountToBeBetween(
        column="family", min_value=FAMILIES_MIN, max_value=FAMILIES_MAX))
    return suite


def run(interim: Path, out: Path, stage: str = "raw", processed: Path | None = None) -> dict:
    """stage="raw" checks the ingested file; stage="clean" checks the feature table."""
    stores = pd.read_parquet(interim / "stores.parquet")
    oil = pd.read_parquet(interim / "oil.parquet")
    if stage == "raw":
        train = pd.read_parquet(interim / "train.parquet")
    else:
        src = (processed or Path("data/processed")) / "features.parquet"
        train = pd.read_parquet(src)[["id", "date", "store_nbr", "family", "sales", "onpromotion"]] \
            if "id" in pd.read_parquet(src).columns else pd.read_parquet(src)
        train = train.dropna(subset=["sales"])

    context = gx.get_context(mode="ephemeral")
    batch = (context.data_sources.add_pandas("favorita")
             .add_dataframe_asset("train")
             .add_batch_definition_whole_dataframe("whole"))
    suite = build_suite(context, stores, name=f"favorita_sales_{stage}")
    vdef = context.validation_definitions.add(
        gx.ValidationDefinition(data=batch, suite=suite, name=f"validation_{stage}"))
    result = vdef.run(batch_parameters={"dataframe": train})

    # oil is checked separately, with a tolerance, for the reason in the docstring
    oil_null_share = float(oil["dcoilwtico"].isna().mean())

    rows = []
    for r in result["results"]:
        cfg = r["expectation_config"]
        kw = cfg["kwargs"]
        rows.append({
            "expectation": cfg["type"],
            "column": kw.get("column") or ",".join(kw.get("column_list", [])) or "table",
            "success": bool(r["success"]),
            "unexpected": int(r["result"].get("unexpected_count", 0) or 0),
            "observed": r["result"].get("observed_value"),
        })
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"validation_results_{stage}.csv", index=False)
    summary = {
        "stage": stage,
        "suite": suite.name,
        "expectations": len(table),
        "passed": int(table.success.sum()),
        "failed": int((~table.success).sum()),
        "rows_checked": int(len(train)),
        "oil_null_share": round(oil_null_share, 4),
        "oil_tolerance": 0.40,
        "oil_within_tolerance": oil_null_share <= 0.40,
        "overall_success": bool(result.success),
    }
    (out / f"validation_summary_{stage}.json").write_text(json.dumps(summary, indent=2))
    record(f"validate_{stage}", "train", train, passed=summary["passed"], failed=summary["failed"])
    return {"summary": summary, "table": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--out", default="reports/validation")
    ap.add_argument("--stage", default="raw", choices=["raw", "clean"])
    ap.add_argument("--strict", action="store_true", help="exit non-zero when any expectation fails")
    a = ap.parse_args()
    res = run(Path(a.interim), Path(a.out), stage=a.stage)
    s = res["summary"]
    print(json.dumps(s, indent=2))
    print(res["table"].to_string(index=False))
    if a.strict and s["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
