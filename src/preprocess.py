"""Preprocess stage: stratified split of the ingested data into train/test.

Outputs (data/processed/):
  - train.parquet  : raw columns, training split
  - test.parquet   : raw columns, test split (held out, never SMOTE'd)

Feature engineering happens downstream via src.features.engineer_features,
so the split is stored with the original columns.
"""
from __future__ import annotations

import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params, project_path
from src.ingest import validate_schema
from src.features import TARGET_COL


def run(params: dict) -> None:
    processed_dir = project_path(params["data"]["processed_dir"])
    df = pd.read_parquet(processed_dir / "ingested.parquet")
    validate_schema(df)

    split_cfg = params["split"]
    train_df, test_df = train_test_split(
        df,
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
        stratify=df[TARGET_COL],
    )

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    tr_rate = train_df[TARGET_COL].mean()
    te_rate = test_df[TARGET_COL].mean()
    print(
        f"Split: train={len(train_df)} (failure rate {100 * tr_rate:.2f}%), "
        f"test={len(test_df)} (failure rate {100 * te_rate:.2f}%)"
    )


def main() -> None:
    run(load_params())


if __name__ == "__main__":
    sys.exit(main())
