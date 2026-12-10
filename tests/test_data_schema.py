"""Data schema tests: the ingested data must match the AI4I 2020 schema."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingest import EXPECTED_COLUMNS, validate_schema


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    from src.config import load_params, project_path

    params = load_params()
    path = project_path(params["data"]["raw_path"])
    return pd.read_csv(path)


def test_schema_valid(raw_df):
    validate_schema(raw_df)  # must not raise


def test_row_count(raw_df):
    assert len(raw_df) == 10000


def test_failure_rate_is_rare(raw_df):
    rate = raw_df["Machine failure"].mean()
    assert 0.02 < rate < 0.05  # ~3.4%: severe imbalance, the reason for PR-AUC


def test_schema_rejects_missing_column(raw_df):
    broken = raw_df.drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(broken)


def test_schema_rejects_nonbinary_target(raw_df):
    broken = raw_df.copy()
    broken.loc[0, "Machine failure"] = 7
    with pytest.raises(ValueError, match="binary"):
        validate_schema(broken)


def test_schema_rejects_duplicates(raw_df):
    broken = pd.concat([raw_df, raw_df.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        validate_schema(broken)


def test_all_expected_columns_present(raw_df):
    assert set(raw_df.columns) == set(EXPECTED_COLUMNS)
    # sanity: the five failure modes exist for multi-label analysis
    for col in ["TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert col in raw_df.columns
