"""Email dataset loading, schema auditing, cleaning, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "label"
CLASS_NAMES = {0: "Legitimate", 1: "Phishing"}

RAW_DATASET_PATH = Path(r"D:\ml practical\Mini0.3\EMAILDATASET\CEAS_08.csv")
LOCAL_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
LOCAL_DATASET_PATH = LOCAL_DATASET_DIR / "email_dataset.csv"


def prepare_local_dataset(
    source_path: Path = RAW_DATASET_PATH,
    target_path: Path = LOCAL_DATASET_PATH,
    sample_size: int = 12000,
    random_state: int = 42,
) -> Path:
    """Create a balanced, clean, self-contained dataset in local project directory."""
    if target_path.exists():
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not source_path.exists():
        raise FileNotFoundError(f"Source email dataset not found at: {source_path}")

    raw_df = pd.read_csv(source_path)
    # Filter empty or malformed rows
    raw_df["subject"] = raw_df["subject"].fillna("")
    raw_df["body"] = raw_df["body"].fillna("")
    raw_df["sender"] = raw_df["sender"].fillna("")
    raw_df["urls"] = raw_df["urls"].fillna(0)

    # Exclude empty body and subject
    valid_mask = (raw_df["subject"].str.strip() != "") | (raw_df["body"].str.strip() != "")
    valid_df = raw_df[valid_mask].copy()

    # Deduplicate before sampling to prevent train-test contamination
    dedup_df = valid_df.drop_duplicates(subset=["subject", "body"]).copy()

    # Balanced stratified sample
    per_class = sample_size // 2
    sampled = (
        dedup_df.groupby(TARGET_COLUMN, group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), per_class), random_state=random_state))
        .reset_index(drop=True)
    )

    sampled.to_csv(target_path, index=False)
    return target_path


def load_and_clean_dataset(
    csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw or local email dataset, audit quality, drop unusable rows, and deduplicate."""
    if csv_path is None:
        if not LOCAL_DATASET_PATH.exists():
            prepare_local_dataset()
        csv_path = LOCAL_DATASET_PATH

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Email dataset not found at: {path}")

    raw_df = pd.read_csv(path)

    expected_cols = ["subject", "body", TARGET_COLUMN]
    for col in expected_cols:
        if col not in raw_df.columns:
            raise ValueError(f"Dataset missing expected column: {col}")

    raw_rows = len(raw_df)
    missing_subj = int(raw_df["subject"].isnull().sum())
    missing_body = int(raw_df["body"].isnull().sum())

    # Impute missing text fields with empty string
    raw_df["subject"] = raw_df["subject"].fillna("")
    raw_df["body"] = raw_df["body"].fillna("")
    if "sender" in raw_df.columns:
        raw_df["sender"] = raw_df["sender"].fillna("")
    else:
        raw_df["sender"] = ""
    if "urls" in raw_df.columns:
        raw_df["urls"] = raw_df["urls"].fillna(0)
    else:
        raw_df["urls"] = 0

    # Ensure label is integer (0 or 1)
    raw_df[TARGET_COLUMN] = raw_df[TARGET_COLUMN].astype(int)

    # Remove exact duplicate text rows (subject + body)
    duplicate_rows = int(raw_df.duplicated(subset=["subject", "body"]).sum())
    clean_df = raw_df.drop_duplicates(subset=["subject", "body"]).reset_index(drop=True)

    # Filter out completely empty messages (both subject and body blank)
    non_blank_mask = (clean_df["subject"].str.strip() != "") | (clean_df["body"].str.strip() != "")
    clean_df = clean_df[non_blank_mask].reset_index(drop=True)

    audit_report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(clean_df)),
        "missing_subject": missing_subj,
        "missing_body": missing_body,
        "duplicate_rows_removed": duplicate_rows,
        "raw_class_counts": {int(k): int(v) for k, v in raw_df[TARGET_COLUMN].value_counts().items()},
        "clean_class_counts": {int(k): int(v) for k, v in clean_df[TARGET_COLUMN].value_counts().items()},
        "columns": list(clean_df.columns),
    }

    return clean_df, audit_report


def get_train_test_split(
    clean_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified 80/20 train-test split."""
    X = clean_df[["subject", "body", "sender", "urls"]]
    y = clean_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test
