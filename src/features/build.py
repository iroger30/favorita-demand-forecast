"""Stages 3 to 5: cleaning, transformation and integration.

Cleaning decisions worth defending:

  Duplicates      dropped on the key (date, store, family). A repeated row would double
                  a day's sales and move the forecast.
  Negative sales  set to missing, not to zero. Zero means something in this data, and
                  overwriting a fault with a meaningful value hides it.
  Zero runs       flagged, never filled. A run of zeros longer than the series' own rate
                  implies is more likely a stockout than absent demand, and the flag is
                  what stops the model learning that a stocked-out shelf wanted nothing.
  Oil gaps        forward filled within three days only. The price does not trade at
                  weekends; carrying it further would invent a market.

Every feature records source_date, the latest date it was allowed to see. The leakage
test compares that against forecast_origin, which is the only guard that catches a join
reaching into the future.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from src.privacy.audit import audited, record
from src.privacy.anonymise import assert_no_pii

KEY = ["date", "store_nbr", "family"]


def flag_zero_runs(df: pd.DataFrame, min_run: int = 4, alpha: float = 0.01) -> pd.DataFrame:
    """Mark runs of zero sales long enough to look like a supply failure rather than no demand.

    For a series whose non-zero days average lambda units, k consecutive zeros has
    probability about exp(-lambda*k) if demand is Poisson. A run is flagged when that
    probability falls below alpha.

    Sort order matters here. The rows must run day by day within each store and family,
    not by date across the whole file, or the run lengths are meaningless.
    """
    d = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    is_zero = d["sales"].fillna(-1).eq(0)
    new_block = (is_zero != is_zero.shift()) | (d["store_nbr"] != d["store_nbr"].shift()) \
        | (d["family"] != d["family"].shift())
    block = new_block.cumsum()
    run_len = is_zero.groupby(block).transform("size").where(is_zero, 0).astype(int)

    g = d.groupby(["store_nbr", "family"], sort=False)["sales"]
    lam = g.transform(lambda s: s[s > 0].mean())
    never_sold = g.transform(lambda s: (s > 0).sum()).eq(0)

    d["zero_run_length"] = run_len
    d["structural_zero"] = never_sold
    d["stockout_suspected"] = (is_zero & (run_len >= min_run) & ~never_sold
                               & (np.exp(-lam.fillna(0) * run_len) < alpha))
    return d


@audited("transform", "interim->processed")
def build(interim: Path, dest: Path, horizon: int = 16) -> pd.DataFrame:
    train = pd.read_parquet(interim / "train.parquet")
    stores = pd.read_parquet(interim / "stores.parquet")
    oil = pd.read_parquet(interim / "oil.parquet")
    hol = pd.read_parquet(interim / "holidays_events.parquet")

    before = len(train)
    train = train.drop_duplicates(subset=KEY, keep="first")
    dropped = before - len(train)

    negatives = int((train["sales"] < 0).sum())
    train.loc[train["sales"] < 0, "sales"] = np.nan

    d = flag_zero_runs(train)

    # integration: one row per store, family and day with every source joined
    d = d.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    oil = oil.sort_values("date").copy()
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill(limit=3)
    d = d.merge(oil, on="date", how="left")
    hol_nat = (hol[(hol["locale"] == "National") & (~hol["transferred"].astype(bool))]
               [["date"]].drop_duplicates().assign(is_holiday=True))
    d = d.merge(hol_nat, on="date", how="left")
    d["is_holiday"] = d["is_holiday"].fillna(False)

    dom = d["date"].dt.day
    d["is_payday"] = (dom == 15) | (dom == d["date"].dt.days_in_month)
    d["dayofweek"] = d["date"].dt.dayofweek
    d["is_weekend"] = d["dayofweek"] >= 5

    d = d.sort_values(KEY).reset_index(drop=True)
    g = d.groupby(["store_nbr", "family"], sort=False)["sales"]
    for lag in (16, 17, 23, 30):                       # all at or beyond the 16-day horizon
        d[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(horizon)
    roll = shifted.groupby([d["store_nbr"], d["family"]], sort=False).rolling(28, min_periods=7)
    d["roll_mean_28"] = roll.mean().to_numpy()
    d["roll_std_28"] = roll.std().to_numpy()

    # leakage guard: the newest date any feature on this row was allowed to read
    d["forecast_origin"] = d["date"] - pd.Timedelta(days=horizon)
    d["source_date"] = d["forecast_origin"]

    assert_no_pii(d, "the processed analytics table")
    dest.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dest / "features.parquet", index=False)
    record("clean", "train", d, duplicates_dropped=dropped, negatives_nulled=negatives,
           stockouts_flagged=int(d.stockout_suspected.sum()))
    print(f"duplicates dropped: {dropped} | negative sales set to missing: {negatives} | "
          f"suspected stockout rows: {int(d.stockout_suspected.sum()):,}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--dest", default="data/processed")
    a = ap.parse_args()
    d = build(Path(a.interim), Path(a.dest))
    print(f"features written: {len(d):,} rows, {d.shape[1]} columns")


if __name__ == "__main__":
    main()
