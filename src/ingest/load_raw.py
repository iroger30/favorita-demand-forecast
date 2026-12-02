"""Stage 1: ingest. CSV in, Parquet out, nothing changed except the container.

The raw zone is read only, so this stage copies rather than cleans. Keeping ingestion
free of judgement is what lets a later argument about a number be settled by rerunning
from the same file.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from src.privacy.audit import audited, record

FILES = {"train": ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
         "test": ["id", "date", "store_nbr", "family", "onpromotion"],
         "stores": ["store_nbr", "city", "state", "type", "cluster"],
         "oil": ["date", "dcoilwtico"],
         "holidays_events": ["date", "type", "locale", "locale_name", "description", "transferred"],
         "transactions": ["date", "store_nbr", "transactions"]}
DATE_COLS = {"train", "test", "oil", "holidays_events", "transactions"}


@audited("ingest", "raw->interim")
def ingest(source: Path, dest: Path) -> pd.DataFrame:
    dest.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, cols in FILES.items():
        p = source / f"{name}.csv"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} is missing. Download the competition files into {source}, or run "
                "scripts/make_sample.py to build a sample with the same schema.")
        df = pd.read_csv(p, parse_dates=["date"] if name in DATE_COLS else None)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name}.csv is missing columns {missing}")
        df.to_parquet(dest / f"{name}.parquet", index=False)
        record("ingest_file", name, df, source=str(p))
        frames[name] = df
    return frames["train"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/sample")
    ap.add_argument("--dest", default="data/interim")
    a = ap.parse_args()
    df = ingest(Path(a.source), Path(a.dest))
    print(f"ingested {len(df):,} sales rows from {a.source} to {a.dest}")


if __name__ == "__main__":
    main()
