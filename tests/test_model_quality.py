"""Model quality gate: the final test-set recall must exceed the configured
minimum. A missed failure in predictive maintenance costs ~50x a false alarm,
so recall is the gate.
"""
from __future__ import annotations

import json

from src.config import load_params, project_path


def test_metrics_exist():
    path = project_path("reports") / "metrics.json"
    assert path.exists(), "Run `dvc repro` first: reports/metrics.json is missing"


def test_recall_above_threshold():
    params = load_params()
    metrics = json.loads((project_path("reports") / "metrics.json").read_text())
    min_recall = params["evaluate"]["min_recall_threshold"]
    assert metrics["recall"] >= min_recall, (
        f"Test recall {metrics['recall']:.3f} below required {min_recall}"
    )


def test_pr_auc_reasonable():
    metrics = json.loads((project_path("reports") / "metrics.json").read_text())
    assert metrics["pr_auc"] > 0.5  # well above the 3.4% baseline
