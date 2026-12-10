"""Train stage: model selection with MLflow experiment tracking.

Grid: {logreg, random_forest, xgboost} x {none, class_weight, smote}
  - SMOTE is applied ONLY inside cross-validation training folds via an
    imblearn Pipeline (see tests/test_no_leakage.py). The test set is never
    resampled.
  - Runs are logged to MLflow (SQLite backend) with CV metrics.
  - The best run (by CV PR-AUC, subject to min_recall) is retrained on the
    full training split, its decision threshold is tuned for recall subject
    to a precision floor, and the model is registered in the MLflow Model
    Registry as 'predictive-maintenance' (Production).
"""
from __future__ import annotations

import json
import pickle
import sys

import mlflow
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import load_params, project_path
from src.features import FEATURE_COLUMNS, build_X_y


def make_model(name: str, imbalance: str, random_state: int, scale_pos_weight: float = 1.0):
    """Build one model configured for the given imbalance strategy.

    class_weight / scale_pos_weight reweight the loss toward the rare class;
    'smote' resamples the training folds synthetically. For logistic
    regression the features are standardized inside the pipeline (never
    outside it, to avoid leakage).
    """
    if name == "logreg":
        clf = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced" if imbalance == "class_weight" else None,
        )
        return ImbPipeline([("scaler", StandardScaler()), ("clf", clf)])

    if name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced" if imbalance == "class_weight" else None,
        )
        return ImbPipeline([("clf", clf)])

    if name == "xgboost":
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
            scale_pos_weight=scale_pos_weight if imbalance == "class_weight" else 1.0,
        )
        return ImbPipeline([("clf", clf)])

    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, imbalance: str, random_state: int, scale_pos_weight: float):
    pipeline = make_model(name, imbalance, random_state, scale_pos_weight)
    if imbalance == "smote":
        # SMOTE is the first step: it only sees the data passed to fit(),
        # i.e. the CV training folds / the final training split.
        return ImbPipeline([("smote", SMOTE(random_state=random_state)), *pipeline.steps])
    return pipeline


def tune_threshold(y_true: np.ndarray, y_proba: np.ndarray, precision_floor: float) -> float:
    """Lowest probability threshold whose precision still meets the floor.

    Lower thresholds -> higher recall. We pick the smallest threshold that
    keeps precision >= floor, maximizing recall (missed failures cost ~50x
    more than false alarms).
    """
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    eligible = np.where(prec[:-1] >= precision_floor)[0]
    if len(eligible) == 0:
        return 0.5
    idx = eligible[np.argmax(rec[:-1][eligible])]
    return float(thr[idx])


def cv_evaluate(pipeline, X: pd.DataFrame, y: pd.Series, folds: int, random_state: int) -> dict:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "pr_auc": "average_precision",
            "recall": "recall",
            "precision": "precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        n_jobs=1,
    )
    return {
        "cv_pr_auc_mean": float(scores["test_pr_auc"].mean()),
        "cv_recall_mean": float(scores["test_recall"].mean()),
        "cv_precision_mean": float(scores["test_precision"].mean()),
        "cv_f1_mean": float(scores["test_f1"].mean()),
        "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
        "cv_pr_auc_std": float(scores["test_pr_auc"].std()),
    }


def run(params: dict) -> None:
    train_cfg = params["train"]
    processed_dir = project_path(params["data"]["processed_dir"])
    models_dir = project_path("models")
    models_dir.mkdir(exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    X, y = build_X_y(train_df)

    # scale_pos_weight = negatives / positives, the standard XGBoost class weighting
    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())

    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    results = []
    for model_name in train_cfg["models"]:
        for imbalance in train_cfg["imbalance_strategies"]:
            pipeline = build_pipeline(
                model_name, imbalance, train_cfg["random_state"], scale_pos_weight
            )
            cv_metrics = cv_evaluate(
                pipeline, X, y, train_cfg["cv_folds"], train_cfg["random_state"]
            )
            tag = f"{model_name}_{imbalance}"
            print(
                f"{tag:35s} PR-AUC={cv_metrics['cv_pr_auc_mean']:.4f} "
                f"recall={cv_metrics['cv_recall_mean']:.4f} "
                f"precision={cv_metrics['cv_precision_mean']:.4f}"
            )

            with mlflow.start_run(run_name=tag) as run:
                mlflow.log_params(
                    {
                        "model": model_name,
                        "imbalance": imbalance,
                        "cv_folds": train_cfg["cv_folds"],
                        "n_features": len(FEATURE_COLUMNS),
                    }
                )
                mlflow.log_metrics(cv_metrics)
                results.append({"run_id": run.info.run_id, "tag": tag,
                                "model": model_name, "imbalance": imbalance, **cv_metrics})

    # Selection: eligible = recall >= min_recall; pick best PR-AUC
    eligible = [r for r in results if r["cv_recall_mean"] >= train_cfg["min_recall"]]
    if not eligible:
        eligible = results  # fall back to everything, selection notes this below
    best = max(eligible, key=lambda r: r["cv_pr_auc_mean"])
    print(f"Selected: {best['tag']} (CV PR-AUC {best['cv_pr_auc_mean']:.4f}, "
          f"CV recall {best['cv_recall_mean']:.4f})")

    # Retrain the winner on the full training split
    final_pipeline = build_pipeline(
        best["model"], best["imbalance"], train_cfg["random_state"], scale_pos_weight
    )
    final_pipeline.fit(X, y)

    # Threshold tuning on out-of-fold predictions of the selected model family
    # (in-sample probabilities would overstate precision; noted in README).
    cv = StratifiedKFold(n_splits=train_cfg["cv_folds"], shuffle=True,
                         random_state=train_cfg["random_state"])
    y_proba_oof = cross_val_predict(
        final_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    precision_floor = params["evaluate"]["precision_floor"]
    threshold = tune_threshold(y, y_proba_oof, precision_floor)

    # Register the model in MLflow
    with mlflow.start_run(run_name=f"final_{best['tag']}"):
        mlflow.log_params({"model": best["model"], "imbalance": best["imbalance"],
                           "threshold": threshold, "selected_from": best["tag"]})
        mlflow.log_metrics(
            {f"final_{k}": v for k, v in best.items()
             if isinstance(v, (int, float)) and k.startswith("cv")}
        )
        mlflow.sklearn.log_model(
            final_pipeline,
            artifact_path="model",
            registered_model_name=mlflow_cfg["registered_model_name"],
        )

    # Persist the serving artifact (pipeline + threshold + metadata)
    artifact = {
        "pipeline": final_pipeline,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": best["model"],
        "imbalance": best["imbalance"],
    }
    with open(models_dir / "best_model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    selection_path = project_path("reports") / "model_selection.json"
    selection_path.parent.mkdir(exist_ok=True)
    selection_path.write_text(json.dumps(
        {"results": [{k: v for k, v in r.items()} for r in results],
         "selected": best["tag"], "threshold": threshold},
        indent=2))


def main() -> None:
    run(load_params())


if __name__ == "__main__":
    sys.exit(main())
