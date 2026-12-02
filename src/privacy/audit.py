"""Privacy audit logging.

Every read, transformation and write leaves one JSON line: who ran it, what it touched,
how many rows, and a hash of the content. The hash is what makes the log useful later,
because it lets anyone prove which exact table produced a given order.

Retention follows the governance framework: audit lines are kept for two years.
"""
from __future__ import annotations
import getpass, hashlib, json, os, time, functools
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

LOG = Path(os.environ.get("AUDIT_LOG", "logs/privacy_audit.jsonl"))


def _actor() -> str:
    return os.environ.get("PIPELINE_ACTOR") or getpass.getuser()


def frame_hash(df: pd.DataFrame) -> str:
    """Content hash of a dataframe, stable across runs on the same data."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def record(action: str, dataset: str, df: pd.DataFrame | None = None, **extra) -> dict:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "actor": _actor(),
        "action": action,
        "dataset": dataset,
        "rows": None if df is None else int(len(df)),
        "columns": None if df is None else int(df.shape[1]),
        "content_sha256_16": None if df is None else frame_hash(df),
        "contains_personal_data": bool(extra.pop("personal", False)),
    }
    entry.update(extra)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def audited(action: str, dataset: str):
    """Wrap a stage so its output is logged with timing, row count and content hash."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            df = out if isinstance(out, pd.DataFrame) else None
            record(action, dataset, df, seconds=round(time.perf_counter() - t0, 3),
                   function=fn.__name__)
            return out
        return inner
    return deco


def read_log(path: Path | str = LOG) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
