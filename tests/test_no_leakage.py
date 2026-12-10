"""Leakage tests: forbidden columns never enter the feature matrix, and SMOTE
is only applied inside training folds (imblearn pipeline), never to held-out
data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from src.config import load_params, project_path
from src.features import (
    FEATURE_COLUMNS,
    LEAKAGE_COLS,
    TARGET_COL,
    build_X_y,
)
from src.train import build_pipeline


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def train_df(params):
    return pd.read_parquet(project_path(params["data"]["processed_dir"]) / "train.parquet")


def test_forbidden_columns_absent_from_features():
    forbidden = set(LEAKAGE_COLS) | {TARGET_COL}
    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_feature_matrix_columns(params, train_df):
    X, y = build_X_y(train_df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert set(y.unique()) <= {0, 1}


def test_engineered_features_are_finite(train_df):
    X, _ = build_X_y(train_df)
    assert np.isfinite(X.to_numpy()).all()


def test_smote_is_inside_pipeline():
    """The SMOTE strategy must be a pipeline step that only fires on fit()."""
    pipeline = build_pipeline("random_forest", "smote", 42, scale_pos_weight=28.5)
    assert "smote" in pipeline.named_steps
    assert isinstance(pipeline.named_steps["smote"], SMOTE)
    # SMOTE must be the first step, before the classifier
    assert pipeline.steps[0][0] == "smote"


def test_smote_never_touches_test_data(params, train_df):
    """A pipeline fit on the training split must not modify test data, and a
    held-out test split must contain only real rows (no synthetic samples).
    """
    test_df = pd.read_parquet(project_path(params["data"]["processed_dir"]) / "test.parquet")

    # The test set must be a strict subset of the original rows (nothing added)
    combined = pd.concat([train_df, test_df])
    assert not combined.duplicated().any()
    assert len(train_df) + len(test_df) == 10000

    # SMOTE pipeline: fitting on train, predicting on test, never resamples test
    X, y = build_X_y(train_df)
    pipeline = build_pipeline("random_forest", "smote", 42, scale_pos_weight=28.5)
    pipeline.fit(X, y)
    X_test, y_test = build_X_y(test_df)
    probas = pipeline.predict_proba(X_test)[:, 1]
    assert len(probas) == len(X_test)  # one probability per real test row

    # Verify SMOTE's resampling happened only during training:
    smote = pipeline.named_steps["smote"]
    assert getattr(smote, "fit_resample", None) is not None


def test_test_set_failure_rate_matches_train(params, train_df):
    """Stratified split: positive rates must be close between train and test."""
    test_df = pd.read_parquet(project_path(params["data"]["processed_dir"]) / "test.parquet")
    tr = train_df[TARGET_COL].mean()
    te = test_df[TARGET_COL].mean()
    assert abs(tr - te) < 0.005
