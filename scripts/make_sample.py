"""Generate a Favorita-shaped sample so the pipeline runs without the Kaggle download.

The real files from the competition are the production input. This sample copies their
schema and their awkward parts on purpose: zero runs that may be stockouts, structural
zeros, payday and weekend lifts, holiday effects, oil gaps on non-trading days, a closed
Christmas Day, duplicated rows and a handful of negative sales. The validation suite has
to catch the last two. Nothing here is Favorita data.

    python scripts/make_sample.py --days 120 --out data/sample
"""
from __future__ import annotations
import argparse, numpy as np, pandas as pd
from pathlib import Path

FAMILIES = ["AUTOMOTIVE","BABY CARE","BEAUTY","BEVERAGES","BOOKS","BREAD/BAKERY","CELEBRATION",
"CLEANING","DAIRY","DELI","EGGS","FROZEN FOODS","GROCERY I","GROCERY II","HARDWARE",
"HOME AND KITCHEN I","HOME AND KITCHEN II","HOME APPLIANCES","HOME CARE","LADIESWEAR",
"LAWN AND GARDEN","LINGERIE","LIQUOR,WINE,BEER","MAGAZINES","MEATS","PERSONAL CARE",
"PET SUPPLIES","PLAYERS AND ELECTRONICS","POULTRY","PREPARED FOODS","PRODUCE",
"SCHOOL AND OFFICE SUPPLIES","SEAFOOD"]
CITIES = ["Quito","Guayaquil","Cuenca","Ambato","Santo Domingo","Machala","Manta","Loja",
          "Latacunga","Riobamba","Esmeraldas","Ibarra","Babahoyo","Quevedo","Playas","Salinas",
          "Daule","Libertad","El Carmen","Cayambe","Puyo","Guaranda"]
STATES = ["Pichincha","Guayas","Azuay","Tungurahua","Santo Domingo de los Tsachilas","El Oro",
          "Manabi","Loja","Cotopaxi","Chimborazo","Esmeraldas","Imbabura","Los Rios",
          "Santa Elena","Pastaza","Bolivar"]
PERISHABLE = {"BREAD/BAKERY","DAIRY","DELI","EGGS","MEATS","POULTRY","PREPARED FOODS","PRODUCE","SEAFOOD"}


def build(days: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    stores = pd.DataFrame({
        "store_nbr": np.arange(1, 55),
        "city": rng.choice(CITIES, 54),
        "state": rng.choice(STATES, 54),
        "type": rng.choice(list("ABCDE"), 54, p=[.32, .20, .28, .11, .09]),
        "cluster": rng.integers(1, 18, 54),
    })
    # store scale: type A busiest, type E smallest. This is the inequality the fairness work tracks.
    scale = stores["type"].map({"A": 3.2, "B": 1.9, "C": 1.0, "D": 0.55, "E": 0.32}).to_numpy()

    dates = pd.date_range("2016-08-01", periods=days, freq="D")
    dates = dates[~((dates.month == 12) & (dates.day == 25))]      # stores close on Christmas Day

    fam_base = pd.Series(rng.gamma(2.0, 6.0, len(FAMILIES)), index=FAMILIES)
    # series-major order (store, family, date) so injected stockout runs are contiguous
    idx = pd.MultiIndex.from_product([stores.store_nbr, FAMILIES, dates],
                                     names=["store_nbr", "family", "date"])
    d = pd.DataFrame(index=idx).reset_index()

    dow = d["date"].dt.dayofweek.to_numpy()
    dom = d["date"].dt.day.to_numpy()
    eom = d["date"].dt.days_in_month.to_numpy()
    s_idx = d["store_nbr"].to_numpy() - 1

    lift = np.ones(len(d))
    lift *= np.where(dow >= 5, 1.45, 1.0)                           # weekend
    lift *= np.where((dom == 15) | (dom == eom), 1.30, 1.0)         # public sector paydays
    holidays = pd.to_datetime(["2016-08-10", "2016-10-09", "2016-11-02", "2016-11-03",
                               "2016-12-24", "2016-12-26", "2016-12-31"])
    lift *= np.where(d["date"].isin(holidays), 1.55, 1.0)

    promo = (rng.random(len(d)) < 0.11).astype(int) * rng.integers(1, 40, len(d))
    lift *= np.where(promo > 0, 1.0 + 0.012 * promo, 1.0)

    mu = fam_base.reindex(d["family"]).to_numpy() * scale[s_idx] * lift
    sales = rng.poisson(mu).astype(float) + rng.gamma(1.4, 1.0, len(d)).round(3)

    # structural zeros: some stores never stock some families
    never = rng.random((54, len(FAMILIES))) < 0.07
    f_idx = pd.Index(FAMILIES).get_indexer(d["family"])
    sales = np.where(never[s_idx, f_idx], 0.0, sales)


    # stockout runs, deliberately more common in the smallest stores, injected within
    # each series so the runs are contiguous days rather than scattered rows
    n_days = len(dates)
    n_series = len(d) // n_days
    grid = sales.reshape(n_series, n_days)
    series_type = stores["type"].to_numpy().repeat(len(FAMILIES))
    p_out = np.where(np.isin(series_type, ["D", "E"]), 0.022, 0.006)
    starts = rng.random((n_series, n_days)) < p_out[:, None]
    out = np.zeros_like(starts)
    for r, c in zip(*np.where(starts)):
        out[r, c:c + rng.integers(4, 8)] = True                    # runs of four to seven days
    grid[out] = 0.0
    sales = grid.reshape(-1)

    d["sales"] = sales.round(3)
    d["onpromotion"] = promo
    d = d.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    d.insert(0, "id", np.arange(len(d)))

    train = d[["id", "date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    # injected faults the validation suite must catch
    bad = rng.choice(train.index, 4, replace=False)
    train.loc[bad, "sales"] = -rng.random(4).round(3) * 20          # negative sales
    train = pd.concat([train, train.sample(6, random_state=1)], ignore_index=True)  # duplicates

    horizon = pd.date_range(dates.max() + pd.Timedelta(days=1), periods=16, freq="D")
    test = (pd.MultiIndex.from_product([horizon, stores.store_nbr, FAMILIES],
                                       names=["date", "store_nbr", "family"]).to_frame(index=False))
    test["onpromotion"] = (rng.random(len(test)) < 0.11).astype(int) * rng.integers(1, 40, len(test))
    test.insert(0, "id", np.arange(len(train), len(train) + len(test)))

    oil = pd.DataFrame({"date": dates,
                        "dcoilwtico": (45 + np.cumsum(rng.normal(0, .55, len(dates)))).round(2)})
    oil.loc[oil["date"].dt.dayofweek >= 5, "dcoilwtico"] = np.nan   # no trading at the weekend

    hol = pd.DataFrame({"date": holidays,
                        "type": ["Holiday", "Holiday", "Holiday", "Holiday", "Additional", "Additional", "Holiday"],
                        "locale": ["National", "Local", "National", "National", "National", "National", "National"],
                        "locale_name": ["Ecuador", "Guayaquil", "Ecuador", "Ecuador", "Ecuador", "Ecuador", "Ecuador"],
                        "description": ["Primer Grito de Independencia", "Independencia de Guayaquil",
                                        "Dia de Difuntos", "Independencia de Cuenca", "Navidad-1",
                                        "Navidad+1", "Primer dia del ano-1"],
                        "transferred": [False, False, False, True, False, False, False]})

    tx = (train[train.sales > 0].groupby(["date", "store_nbr"], as_index=False)
          .agg(transactions=("sales", "size")))
    tx["transactions"] = (tx["transactions"] * rng.uniform(1.4, 2.6, len(tx))).round().astype(int)

    # the only personal data in the system: planner identities on the override log
    try:
        from faker import Faker
        fk = Faker("en_GB"); Faker.seed(11)
        names = [fk.name() for _ in range(40)]
        emails = [f"{n.split()[0].lower()}.{n.split()[-1].lower()}@example-grocer.com" for n in names]
        phones = [fk.msisdn()[:11] for _ in range(40)]
    except Exception:
        names = [f"Planner {i}" for i in range(40)]
        emails = [f"planner{i}@example-grocer.com" for i in range(40)]
        phones = [f"0770000{i:04d}" for i in range(40)]
    k = 40
    ovr = pd.DataFrame({
        "timestamp": rng.choice(dates, k),
        "store_nbr": rng.integers(1, 55, k),
        "family": rng.choice(FAMILIES, k),
        "recommended_order": rng.integers(5, 400, k),
        "planner_order": rng.integers(5, 400, k),
        "reason": rng.choice(["promotion not in system", "local event", "delivery delay",
                              "shelf space", "supplier shortage"], k),
        "planner_name": names, "planner_email": emails, "planner_phone": phones,
    })
    return stores, train, test, oil, hol, tx, ovr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stores, train, test, oil, hol, tx, ovr = build(a.days)
    for name, df in [("stores", stores), ("train", train), ("test", test), ("oil", oil),
                     ("holidays_events", hol), ("transactions", tx)]:
        df.to_csv(out / f"{name}.csv", index=False)
    ovr.to_csv(Path("governance") / "override_log_raw.csv", index=False)
    print(f"sample written to {out}: train={len(train):,} rows, "
          f"{train.store_nbr.nunique()} stores, {train.family.nunique()} families, "
          f"{train.date.nunique()} days")
    print(f"override log with planner identities written to governance/override_log_raw.csv ({len(ovr)} rows)")


if __name__ == "__main__":
    main()
