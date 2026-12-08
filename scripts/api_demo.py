"""Demonstrate the Module 4 prediction service end to end.

Starts nothing by itself. Run the service first, then this script:

    uvicorn api.main:app --port 8000
    python scripts/api_demo.py

It sends four requests and prints a transcript suitable for pasting into a
presentation appendix: a health check, a forecast for a large store, a forecast
for a small store, and a request the service should refuse.

Writes reports/evidence/api_demo_output.txt so the run leaves a record.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = Path("reports/evidence/api_demo_output.txt")

LARGE_STORE = {
    "store_nbr": 36, "family": "GROCERY I", "date": "2017-02-12", "onpromotion": 0,
    "lag_16": 12.186, "lag_17": 28.49, "lag_23": 16.327, "lag_30": 17.389,
    "roll_mean_28": 23.3546, "roll_std_28": 8.0752, "dcoilwtico": 63.81,
    "type": "A", "city": "Libertad", "cluster": 4, "is_holiday": False,
}
SMALL_STORE = {
    "store_nbr": 15, "family": "EGGS", "date": "2017-02-12", "onpromotion": 0,
    "lag_16": 9.228, "lag_17": 3.575, "lag_23": 16.505, "lag_30": 15.777,
    "roll_mean_28": 10.505, "roll_std_28": 5.2651, "dcoilwtico": 63.81,
    "type": "E", "city": "Esmeraldas", "cluster": 10, "is_holiday": False,
}
INVALID = dict(SMALL_STORE, store_nbr=99)   # outside the valid range of 1 to 54

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def call(method: str, path: str, payload: dict | None = None) -> None:
    url = BASE + path
    say(f"$ curl -s -X {method} {url}" + (" -d '<payload>'" if payload else ""))
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body, status = r.read().decode(), r.status
    except urllib.error.HTTPError as e:
        body, status = e.read().decode(), e.code
    except urllib.error.URLError as e:
        say(f"  could not reach {BASE}: {e.reason}")
        say("  start the service first:  uvicorn api.main:app --port 8000")
        say()
        return
    say(f"HTTP {status}")
    try:
        say(json.dumps(json.loads(body), indent=2)[:1200])
    except json.JSONDecodeError:
        say(body[:800])
    say()


say("Favorita demand forecast service, demonstration run")
say(f"Target {BASE}   {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}")
say("=" * 68)
say()

say("1. Is the service up, and are both models loaded?")
call("GET", "/health")

say("2. A forecast for a large store, type A, Libertad")
call("POST", "/predict", LARGE_STORE)

say("3. The same date for a small store, type E, Esmeraldas")
call("POST", "/predict", SMALL_STORE)

say("4. A store number outside the estate, which the service should refuse")
call("POST", "/predict", INVALID)

say("Read the two forecasts together with the fairness report. The service returns a")
say("number for both stores with equal confidence, and the model is measurably less")
say("accurate for the smaller one. The planner review step exists for that reason.")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
print(f"\nwritten to {OUT}")
