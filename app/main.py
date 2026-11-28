"""MP192 prediction service.  uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import json
import logging
import os
import sys
import time
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib"))
FEATURES = ["rainfall_mm", "fertilizer_kg", "sowing_delay_days", "irrigation_count",
            "soil_ph", "farm_acres", "seed_variety", "tehsil"]


class JsonFormatter(logging.Formatter):
    """One JSON object per log line."""

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
               "logger": record.name, "message": record.getMessage()}
        out.update(getattr(record, "extra_fields", {}))
        return json.dumps(out)


logger = logging.getLogger("mp192")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)          # stdout only, never a file
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class PredictRequest(BaseModel):
    rainfall_mm: float = Field(..., ge=0, le=5000, description="rain during the season, mm")
    fertilizer_kg: float = Field(..., ge=10, description="client rule: below 10 is a typing mistake")
    sowing_delay_days: float = Field(..., ge=0, le=365)
    irrigation_count: int = Field(..., ge=0, le=100)
    soil_ph: float = Field(..., ge=0, le=14)
    farm_acres: float = Field(..., gt=0, le=20, description="client rule: above 20 is impossible")
    seed_variety: Literal["HD-2967", "PBW-343", "DBW-187"]
    tehsil: Literal["Tehsil North", "Tehsil South", "Tehsil West"]


class PredictResponse(BaseModel):
    prediction: float = Field(..., description="wheat yield, quintals per acre")


app = FastAPI(title="MP192 wheat yield service", version="1.0")


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    row = pd.DataFrame([req.model_dump()])[FEATURES]
    value = round(float(get_model().predict(row)[0]), 4)
    logger.info("prediction served", extra={"extra_fields": {
        "event": "predict", "prediction": value, "inputs": req.model_dump(),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2)}})
    return PredictResponse(prediction=value)
