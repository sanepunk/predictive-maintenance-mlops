"""Load the trained model artifact and apply shared feature engineering."""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.schemas import PredictionRequest


def _find_repo_root() -> Path:
    """Locate the repo root whether running from source or the Docker image."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd(), Path("/app")):
        if (candidate / "models" / "best_model.pkl").exists():
            return candidate
    return Path.cwd()


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    root = _find_repo_root()
    with open(root / "models" / "best_model.pkl", "rb") as f:
        return pickle.load(f)


def request_to_feature_row(req: PredictionRequest) -> pd.DataFrame:
    """Mirror the offline schema so src.features.engineer_features applies."""
    return pd.DataFrame(
        [
            {
                "Air temperature [K]": req.air_temperature,
                "Process temperature [K]": req.process_temperature,
                "Rotational speed [rpm]": req.rotational_speed,
                "Torque [Nm]": req.torque,
                "Tool wear [min]": req.tool_wear,
                "Type": req.product_type,
            }
        ]
    )


def predict(req: PredictionRequest) -> dict:
    from src.features import engineer_features

    artifact = load_artifact()
    X = engineer_features(request_to_feature_row(req))
    proba = float(artifact["pipeline"].predict_proba(X)[:, 1][0])
    return {
        "failure_probability": proba,
        "failure_prediction": int(proba >= artifact["threshold"]),
        "threshold": artifact["threshold"],
        "model": artifact["model_name"],
    }
