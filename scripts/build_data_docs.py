"""Run both validation gates in a file-backed Great Expectations project and build Data Docs.

This writes the gx/ project folder and the HTML report the screenshots in the deck come from.

    python scripts/build_data_docs.py
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import great_expectations as gx
from great_expectations.checkpoint import UpdateDataDocsAction
from src.ingest.validate import build_suite

ROOT = Path(".")
context = gx.get_context(mode="file", project_root_dir=str(ROOT))
stores = pd.read_parquet("data/interim/stores.parquet")

frames = {
    "raw": pd.read_parquet("data/interim/train.parquet"),
    "clean": pd.read_parquet("data/processed/features.parquet")
             [["id", "date", "store_nbr", "family", "sales", "onpromotion"]].dropna(subset=["sales"]),
}
ds = context.data_sources.add_or_update_pandas("favorita")
for stage, df in frames.items():
    asset = ds.add_dataframe_asset(f"train_{stage}") if f"train_{stage}" not in [a.name for a in ds.assets] \
        else ds.get_asset(f"train_{stage}")
    bd = (asset.add_batch_definition_whole_dataframe("whole")
          if "whole" not in [b.name for b in asset.batch_definitions]
          else asset.get_batch_definition("whole"))
    suite = build_suite(context, stores, name=f"favorita_sales_{stage}")
    vdef = context.validation_definitions.add_or_update(
        gx.ValidationDefinition(data=bd, suite=suite, name=f"validation_{stage}"))
    cp = context.checkpoints.add_or_update(gx.Checkpoint(
        name=f"checkpoint_{stage}", validation_definitions=[vdef],
        actions=[UpdateDataDocsAction(name="update_docs")]))
    res = cp.run(batch_parameters={"dataframe": df})
    print(f"{stage}: success={res.success}")

context.build_data_docs()
site = next(ROOT.glob("gx/uncommitted/data_docs/local_site/index.html"), None)
print("data docs:", site)
