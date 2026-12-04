"""Validated FastAPI interface for churn-risk scores."""
from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from serving.schemas import PredictionRequest, PredictionResponse

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "model_pipeline.joblib"
app = FastAPI(title="Customer Churn Risk API", version="1.0.0")
bundle = None


@app.on_event("startup")
def load_model():
    global bundle
    if ARTIFACT.exists():
        bundle = joblib.load(ARTIFACT)


@app.get("/health")
def health():
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if bundle is None:
        raise HTTPException(status_code=503,
                            detail="Scoring unavailable; queue customer for manual review")
    expected = bundle["feature_columns"]
    actual = set(request.features)
    missing, extra = set(expected) - actual, actual - set(expected)
    if missing or extra:
        raise HTTPException(status_code=422, detail={
            "missing_features": sorted(missing), "unexpected_features": sorted(extra)
        })
    values = {}
    for name in expected:
        value = request.features[name]
        kind = bundle["feature_types"][name]
        if value is None:
            values[name] = np.nan
        elif kind == "numeric":
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise HTTPException(status_code=422, detail=f"{name} must be finite numeric or null")
            values[name] = float(value)
        elif not isinstance(value, str):
            raise HTTPException(status_code=422, detail=f"{name} must be a string category or null")
        else:
            values[name] = value
    try:
        probability = float(bundle["pipeline"].predict_proba(pd.DataFrame([values]))[0, 1])
        threshold = float(bundle["threshold"])
        return {
            "customer_id": request.customer_id,
            "churn_probability": probability,
            "decision": "RETENTION_OUTREACH" if probability >= threshold else "STANDARD_MONITORING",
            "threshold": threshold,
        }
    except Exception as exc:
        raise HTTPException(status_code=503,
                            detail="Scoring failed; queue customer for manual review") from exc
