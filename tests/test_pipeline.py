"""Unit tests for the pipeline's data processing functions.

These run in CI against the sample. They are deliberately about behaviour that would
break a forecast, not about code coverage.
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd, pytest

os.environ.setdefault("ANON_SALT", "test-salt-not-for-production")

from src.features.build import flag_zero_runs, KEY
from src.privacy.anonymise import scan, anonymise, pseudonym, assert_no_pii
from src.privacy.audit import frame_hash
from src.monitor.bias import usable


def _series(sales, store=1, family="DAIRY", start="2016-08-01"):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(sales)),
                         "store_nbr": store, "family": family, "sales": sales})


def test_long_zero_run_is_flagged_as_a_suspected_stockout():
    d = flag_zero_runs(_series([12, 14, 11, 0, 0, 0, 0, 0, 13, 12]))
    assert d["stockout_suspected"].sum() == 5


def test_short_zero_run_is_left_alone():
    d = flag_zero_runs(_series([12, 14, 0, 0, 13, 12]))
    assert not d["stockout_suspected"].any()


def test_a_family_never_sold_is_structural_not_a_stockout():
    d = flag_zero_runs(_series([0] * 10))
    assert d["structural_zero"].all()
    assert not d["stockout_suspected"].any()


def test_duplicate_keys_are_detectable_before_they_double_a_day():
    d = pd.concat([_series([5, 6, 7])] * 2, ignore_index=True)
    assert d.duplicated(subset=KEY).sum() == 3


def test_pii_scan_finds_names_emails_and_phones():
    df = pd.DataFrame({"planner_name": ["Ada Lovelace"], "planner_email": ["ada@example.com"],
                       "planner_phone": ["07700900123"], "store_nbr": [1]})
    found = scan(df)
    assert set(found) == {"planner_name", "planner_email", "planner_phone"}


def test_anonymise_removes_identifiers_and_keeps_a_stable_pseudonym():
    df = pd.DataFrame({"planner_name": ["Ada Lovelace", "Ada Lovelace", "Alan Turing"],
                       "planner_email": ["a@x.com"] * 3, "planner_phone": ["07700900123"] * 3,
                       "store_nbr": [1, 2, 3]})
    out = anonymise(df)
    assert not {"planner_name", "planner_email", "planner_phone"} & set(out.columns)
    assert out.planner_id.iloc[0] == out.planner_id.iloc[1]      # same person, same token
    assert out.planner_id.iloc[0] != out.planner_id.iloc[2]
    assert "Lovelace" not in out.to_csv()


def test_pseudonym_does_not_reveal_the_input():
    assert "Ada" not in pseudonym("Ada Lovelace")


def test_the_gate_stops_personal_data_reaching_the_analytics_zone():
    with pytest.raises(ValueError, match="Personal data"):
        assert_no_pii(pd.DataFrame({"planner_email": ["a@b.com"]}), "processed")


def test_frame_hash_is_stable_and_sensitive():
    a = pd.DataFrame({"x": [1, 2, 3]})
    assert frame_hash(a) == frame_hash(a.copy())
    assert frame_hash(a) != frame_hash(pd.DataFrame({"x": [1, 2, 4]}))


def test_usable_excludes_stockouts_structural_zeros_and_missing_sales():
    d = pd.DataFrame({"stockout_suspected": [False, True, False, False],
                      "structural_zero": [False, False, True, False],
                      "sales": [4.0, 0.0, 0.0, np.nan]})
    assert usable(d).tolist() == [1, 0, 0, 0]
