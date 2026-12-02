"""PII detection and removal.

Favorita's sales files hold no personal data. The override log does: planners sign their
decisions. That log is the one place where this project touches a person, so the controls
live here rather than in a paragraph about a future risk.

Two jobs:
  scan(df)         find direct identifiers by pattern, so the raw zone can be gated
  anonymise(df)    replace them with a salted pseudonym that still joins across runs
"""
from __future__ import annotations
import hashlib, hmac, os, re
import pandas as pd

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
PHONE = re.compile(r"^\+?[\d][\d\s()-]{8,16}$")
NAME_COLS = re.compile(r"(name|surname|firstname|lastname|full_?name)", re.I)
ID_COLS = re.compile(r"(email|phone|mobile|msisdn|passport|national_?id|ssn|nin|address|postcode)", re.I)

DIRECT_IDENTIFIERS = ["planner_name", "planner_email", "planner_phone"]
SALT_ENV = "ANON_SALT"


def _salt() -> bytes:
    s = os.environ.get(SALT_ENV)
    if not s:
        raise RuntimeError(
            f"{SALT_ENV} is not set. The pseudonym must not be reproducible by anyone who "
            "holds the data alone, so the salt is supplied at run time and stored in the "
            "secret manager, never in the repository."
        )
    return s.encode()


def scan(df: pd.DataFrame, sample: int = 2000) -> dict[str, str]:
    """Return {column: reason} for every column that looks like a direct identifier."""
    found: dict[str, str] = {}
    s = df.head(sample)
    for c in df.columns:
        if ID_COLS.search(str(c)):
            found[c] = "column name matches an identifier pattern"
            continue
        if NAME_COLS.search(str(c)):
            found[c] = "column name suggests a person's name"
            continue
        if not (pd.api.types.is_object_dtype(s[c]) or pd.api.types.is_string_dtype(s[c])):
            continue                                   # dates and numbers are not identifiers
        col = s[c].dropna().astype(str)
        if col.empty:
            continue
        digits = col.str.count(r"\d")
        if (digits >= 9).mean() > 0.5 and col.str.contains(r"[.]").mean() > 0.5:
            continue                                   # decimals, not phone numbers
        if col.str.match(EMAIL).mean() > 0.5:
            found[c] = "values look like email addresses"
        elif col.str.match(PHONE).mean() > 0.5:
            found[c] = "values look like telephone numbers"
    return found


def pseudonym(value: str, length: int = 12) -> str:
    """Salted HMAC. Same person gives the same token, and the token does not reverse."""
    return hmac.new(_salt(), str(value).encode(), hashlib.sha256).hexdigest()[:length]


def anonymise(df: pd.DataFrame, identifiers: list[str] | None = None,
              pseudonymise: str = "planner_name") -> pd.DataFrame:
    """Drop direct identifiers and keep one salted pseudonym so overrides stay linkable."""
    out = df.copy()
    ids = identifiers if identifiers is not None else [c for c in DIRECT_IDENTIFIERS if c in out.columns]
    if pseudonymise in out.columns:
        out.insert(0, "planner_id", out[pseudonymise].map(pseudonym))
    out = out.drop(columns=[c for c in ids if c in out.columns])
    return out


def assert_no_pii(df: pd.DataFrame, where: str) -> None:
    """Gate. The pipeline stops rather than write personal data into the analytics zone."""
    hits = scan(df)
    if hits:
        raise ValueError(f"Personal data reached {where}: {hits}. "
                         "Anonymise before this stage or stop the run.")
