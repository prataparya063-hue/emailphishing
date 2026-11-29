"""Integration tests for dataset pipeline and stratified train-test splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_pipeline import get_train_test_split, load_and_clean_dataset


def test_load_and_clean_dataset_integrity() -> None:
    df, report = load_and_clean_dataset()

    assert len(df) > 0
    assert "subject" in df.columns
    assert "body" in df.columns
    assert "label" in df.columns
    assert report["clean_rows"] == len(df)
    assert set(df["label"].unique()) <= {0, 1}


def test_stratified_split_proportions() -> None:
    df, _ = load_and_clean_dataset()
    X_train, X_test, y_train, y_test = get_train_test_split(df, test_size=0.2, random_state=42)

    total_len = len(df)
    assert len(X_train) + len(X_test) == total_len
    assert abs(len(X_test) / total_len - 0.20) < 0.01

    # Check stratification
    train_phish_prop = (y_train == 1).mean()
    test_phish_prop = (y_test == 1).mean()
    assert abs(train_phish_prop - test_phish_prop) < 0.02

    # Check index disjointness (no leakage)
    assert set(X_train.index).isdisjoint(set(X_test.index))
