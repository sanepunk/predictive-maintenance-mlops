"""Evaluate stage: held-out test set metrics, plots, and explainability.

Produces in reports/:
  - metrics.json           : test recall/precision/F1/PR-AUC, threshold, confusion matrix
  - confusion_matrix.png
  - pr_curve.png
  - shap_summary.png       : SHAP (TreeExplainer) on the final model, if tree-based
  - permutation_importance.png : cross-model comparison on the test set
"""
from __future__ import annotations

import json
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance as sk_permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

from src.config import load_params, project_path
from src.features import build_X_y
from src.train import build_pipeline


def plot_confusion_matrix(y_true, y_pred, out_path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["no failure", "failure"],
                yticklabels=["no failure", "failure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold chosen for recall)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curve(y_true, y_proba, out_path) -> None:
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(rec, prec, label=f"PR curve (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve on the test set")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def shap_summary(model, X_test, out_path) -> None:
    import shap

    estimator = model
    # unwrap imblearn pipeline if present
    if hasattr(model, "steps"):
        estimator = model.steps[-1][1]
    if not hasattr(estimator, "feature_importances_") and not hasattr(
        estimator, "get_booster"
    ):
        print("Final model is not tree-based; skipping SHAP.")
        return
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):  # some classifiers return a list per class
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    fig = plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"SHAP summary written to {out_path}")


def run(params: dict) -> None:
    reports_dir = project_path(params["evaluate"]["reports_dir"])
    reports_dir.mkdir(exist_ok=True)
    models_dir = project_path("models")

    test_df = pd.read_parquet(project_path(params["data"]["processed_dir"]) / "test.parquet")
    X_test, y_test = build_X_y(test_df)

    with open(models_dir / "best_model.pkl", "rb") as f:
        artifact = pickle.load(f)
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    metrics = {
        "model": artifact["model_name"],
        "imbalance_strategy": artifact["imbalance"],
        "threshold": threshold,
        "recall": float(recall_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "n_test": int(len(y_test)),
        "n_failures": int(y_test.sum()),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    plot_confusion_matrix(y_test, y_pred, reports_dir / "confusion_matrix.png")
    plot_pr_curve(y_test, y_proba, reports_dir / "pr_curve.png")

    # SHAP on the final model (tree-based only)
    try:
        shap_summary(pipeline, X_test, reports_dir / "shap_summary.png")
    except Exception as exc:  # SHAP failures should not break the pipeline
        print(f"SHAP skipped: {exc}")

    # Permutation importance for the final model
    try:
        r = sk_permutation_importance(
            pipeline, X_test, y_test, n_repeats=10, random_state=42, scoring="average_precision"
        )
        order = np.argsort(r.importances_mean)[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(
            np.array(X_test.columns)[order][::-1],
            r.importances_mean[order][::-1],
        )
        ax.set_title("Permutation importance (PR-AUC drop), final model")
        ax.set_xlabel("Mean PR-AUC decrease")
        fig.tight_layout()
        fig.savefig(reports_dir / "permutation_importance.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"Permutation importance skipped: {exc}")

    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))

    # Log everything to MLflow as the final evaluation run
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="final_evaluation"):
        mlflow.log_params({"model": metrics["model"],
                           "threshold": threshold})
        mlflow.log_metrics(
            {k: v for k, v in metrics.items()
             if isinstance(v, (int, float)) and k != "n_test"}
        )
        mlflow.log_artifacts(str(reports_dir), artifact_path="reports")


def main() -> None:
    run(load_params())


if __name__ == "__main__":
    sys.exit(main())
