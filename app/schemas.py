"""Pydantic request/response models for the /predict endpoint."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Raw sensor readings for one machine; must match the AI4I 2020 columns."""

    air_temperature: float = Field(..., ge=200, le=400, description="Air temperature [K]")
    process_temperature: float = Field(..., ge=200, le=400, description="Process temperature [K]")
    rotational_speed: float = Field(..., ge=0, le=5000, description="Rotational speed [rpm]")
    torque: float = Field(..., ge=0, le=100, description="Torque [Nm]")
    tool_wear: float = Field(..., ge=0, le=400, description="Tool wear [min]")
    product_type: str = Field("L", pattern="^[LMH]$", description="Product quality type L/M/H")


class PredictionResponse(BaseModel):
    failure_probability: float
    failure_prediction: int
    threshold: float
    model: str
    model_version: str | None = None
