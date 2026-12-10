"""Ingest stage: load the raw AI4I 2020 CSV, validate schema, write cleaned parquet.

The AI4I 2020 Predictive Maintenance Dataset (UCI, id 601, CC BY 4.0) is
committed at data/raw/ so the pipeline runs fully offline and reproducibly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.config import load_params, project_path

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

NUMERIC_COLS = [
    "UDI",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

EXPECTED_DTYPES = {col: "float64" for col in NUMERIC_COLS}
EXPECTED_DTYPES["Product ID"] = "object"
EXPECTED_DTYPES["Type"] = "object"


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if the raw data does not match the AI4I 2020 schema."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        raise ValueError(f"Unexpected columns: {extra}")

    for col in NUMERIC_COLS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' is not numeric (got {df[col].dtype})")

    if df["Type"].isin(["L", "M", "H"]).sum() != len(df):
        raise ValueError("Column 'Type' contains values outside {L, M, H}")

    if not df["Machine failure"].isin([0, 1]).all():
        raise ValueError("Target 'Machine failure' must be binary 0/1")

    dupes = df.duplicated().sum()
    if dupes:
        raise ValueError(f"{dupes} duplicated rows found")

    if df.isna().any().any():
        raise ValueError("Null values found in raw data")

    if len(df) == 0:
        raise ValueError("Empty dataset")


def run(raw_path: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    validate_schema(df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    n_fail = int(df["Machine failure"].sum())
    print(
        f"Ingested {len(df)} rows, {n_fail} failures "
        f"({100 * n_fail / len(df):.2f}% positive rate) -> {out_path}"
    )
    return df


def main() -> None:
    params = load_params()
    run(
        project_path(params["data"]["raw_path"]),
        project_path(params["data"]["processed_dir"]) / "ingested.parquet",
    )


if __name__ == "__main__":
    sys.exit(main())
