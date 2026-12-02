"""FastAPI service for the Favorita demand forecast.

Two endpoints beyond the health check, because the Module 1 charter asks for a
recommendation that a planner reviews, not an order the system places.

    POST /predict          sixteen-day-ahead demand for one store, family and day
    POST /predict/batch    the same for many rows
    GET  /health           liveness, and whether both models loaded

Run it:
    uvicorn api.main:app --reload --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' \
      -d '{"store_nbr":44,"family":"GROCERY I","date":"2017-01-28","onpromotion":12,
           "lag_16":820.0,"lag_17":790.0,"lag_23":845.0,"lag_30":810.0,
           "roll_mean_28":812.4,"roll_std_28":96.1,"dcoilwtico":52.3,
           "type":"A","city":"Quito","cluster":14}'
"""
from __future__ import annotations
from contextlib import asynccontextmanager
from datetime import date as _date
from pathlib import Path
from typing import Literal
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODELS = Path("models")
_state: dict = {}


@asynccontextmanager
async def _lifespan(app: FastAPI):
    for key, fname in [("regressor", "demand_forecaster.joblib"), ("classifier", "stockout_classifier.joblib")]:
        p = MODELS / fname
        _state[key] = joblib.load(p) if p.exists() else None
    yield
    _state.clear()


app = FastAPI(title="Favorita demand forecast",
              description="Sixteen-day demand forecast and stockout risk for Corporacion Favorita stores. "
                          "The model recommends and the planner decides, per the Module 1 Ethical AI Charter.",
              version="1.0.0", lifespan=_lifespan)


class Row(BaseModel):
    store_nbr: int = Field(..., ge=1, le=54)
    family: str
    date: _date
    onpromotion: int = Field(0, ge=0)
    lag_16: float
    lag_17: float
    lag_23: float
    lag_30: float
    roll_mean_28: float
    roll_std_28: float
    dcoilwtico: float | None = None
    type: Literal["A", "B", "C", "D", "E"]
    city: str
    cluster: int = Field(..., ge=1, le=17)
    is_holiday: bool = Field(False, description="Pass the national or local holiday flag for this date. "
                                                "The service cannot look it up, so a caller that omits it "
                                                "gets a forecast that treats the day as ordinary trading.")


class Prediction(BaseModel):
    forecast_units: float
    stockout_risk: float | None
    store_nbr: int
    family: str
    date: _date
    note: str


def _frame(r: Row) -> pd.DataFrame:
    d = pd.Timestamp(r.date)
    return pd.DataFrame([{
        "lag_16": r.lag_16, "lag_17": r.lag_17, "lag_23": r.lag_23, "lag_30": r.lag_30,
        "roll_mean_28": r.roll_mean_28, "roll_std_28": r.roll_std_28,
        "onpromotion": r.onpromotion, "dcoilwtico": r.dcoilwtico,
        "dayofweek": d.dayofweek, "cluster": r.cluster,
        "is_holiday": int(r.is_holiday), "is_payday": int(d.day == 15 or d.day == d.days_in_month),
        "is_weekend": int(d.dayofweek >= 5),
        "family": r.family, "type": r.type, "city": r.city,
    }])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "regressor_loaded": _state.get("regressor") is not None,
            "classifier_loaded": _state.get("classifier") is not None}


@app.post("/predict", response_model=Prediction)
def predict(row: Row) -> Prediction:
    if _state.get("regressor") is None:
        raise HTTPException(503, "Model not loaded. Run python -m src.models.train first.")
    X = _frame(row)
    yhat = float(_state["regressor"].predict(X)[0])
    risk = None
    if _state.get("classifier") is not None:
        risk = round(float(_state["classifier"].predict_proba(X)[0, 1]), 4)
    return Prediction(forecast_units=round(max(yhat, 0.0), 2), stockout_risk=risk,
                      store_nbr=row.store_nbr, family=row.family, date=row.date,
                      note="Recommendation only. No order is released without planner review.")


@app.post("/predict/batch")
def predict_batch(rows: list[Row]) -> list[Prediction]:
    return [predict(r) for r in rows]
