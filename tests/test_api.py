"""FastAPI contract tests: /predict accepts valid sensor readings and rejects
out-of-range input with 422.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551.0,
    "torque": 42.8,
    "tool_wear": 214.0,
    "product_type": "L",
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "threshold" in body


def test_predict_valid():
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["failure_prediction"] in (0, 1)
    assert body["model"] in ("logreg", "random_forest", "xgboost")


def test_predict_invalid_type_rejected():
    bad = dict(VALID_PAYLOAD, product_type="X")
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_out_of_range_rejected():
    bad = dict(VALID_PAYLOAD, torque=250.0)  # > 100 Nm physical limit
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_missing_field_rejected():
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "tool_wear"}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_root():
    resp = client.get("/")
    assert resp.status_code == 200
    assert any("predict" in ep for ep in resp.json()["endpoints"])
