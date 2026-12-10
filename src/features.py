"""Feature engineering shared by training, evaluation and serving.

Deterministic (no fitted state): the same transformation is applied offline
during training and online in the FastAPI app, so train/serve skew is
impossible by construction.

Engineered features (rationale in README):
  - temp_diff  : Process temperature [K] - Air temperature [K]
                 (heat dissipation margin; small values precede HDF failures)
  - power_kw   : Torque [Nm] x angular speed -> mechanical power in kW
                 (strains the drive chain; drives PWF/OSF failures)
  - torque_wear_interaction : Torque x Tool wear (overstrain compound stress)

One-hot encoding of Type (L/M/H) uses fixed categories so it never depends
on the data seen at fit time.

Leakage rule: UDI, Product ID and the failure-mode labels TWF/HDF/PWF/OSF/RNF
are excluded. See tests/test_no_leakage.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEAKAGE_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET_COL = "Machine failure"
PRODUCT_TYPES = ["L", "M", "H"]

BASE_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]

ENGINEERED_FEATURES = [
    "temp_diff",
    "power_kw",
    "torque_wear_interaction",
    "type_L",
    "type_M",
    "type_H",
]

FEATURE_COLUMNS = BASE_FEATURES + ENGINEERED_FEATURES


def angular_speed_rad_s(rpm: float) -> float:
    return rpm * 2.0 * np.pi / 60.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix for the given rows (columns exactly FEATURE_COLUMNS)."""
    out = pd.DataFrame(index=df.index)
    out["air_temperature"] = df["Air temperature [K]"]
    out["process_temperature"] = df["Process temperature [K]"]
    out["rotational_speed"] = df["Rotational speed [rpm]"]
    out["torque"] = df["Torque [Nm]"]
    out["tool_wear"] = df["Tool wear [min]"]

    out["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    out["power_kw"] = (df["Torque [Nm]"] * angular_speed_rad_s(df["Rotational speed [rpm]"])) / 1000.0
    out["torque_wear_interaction"] = df["Torque [Nm]"] * df["Tool wear [min]"]

    for t in PRODUCT_TYPES:
        out[f"type_{t}"] = (df["Type"] == t).astype(float)

    return out[FEATURE_COLUMNS]


def build_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = engineer_features(df)
    y = df[TARGET_COL]
    return X, y
