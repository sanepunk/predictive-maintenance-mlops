"""FastAPI serving for the predictive maintenance model.

Endpoints:
  GET  /         : service info
  GET  /health   : liveness + model load check
  POST /predict  : machine failure probability from sensor readings
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable when running from the repo root or the Docker image
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402

from app.model_loader import load_artifact, predict  # noqa: E402
from app.schemas import PredictionRequest, PredictionResponse  # noqa: E402

app = FastAPI(
    title="Predictive Maintenance API",
    description="Predicts machine failure from AI4I 2020-style sensor readings",
    version="1.0.0",
)


@app.get("/")
def root() -> dict:
    return {
        "service": "predictive-maintenance-api",
        "endpoints": ["/health", "/predict", "/docs"],
    }


@app.get("/health")
def health() -> dict:
    artifact = load_artifact()
    return {
        "status": "ok",
        "model": artifact["model_name"],
        "threshold": artifact["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_failure(req: PredictionRequest) -> PredictionResponse:
    return PredictionResponse(**predict(req))
