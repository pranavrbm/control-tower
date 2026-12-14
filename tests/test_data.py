"""Tests for the data preprocessing pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from control_tower.ml.data import (
    DELAY_DAYS_COL,
    DROPPED_LEAKAGE_COLUMNS,
    EXTRA_TARGET_COLUMNS,
    FEATURE_COLUMNS,
    RAW_ACTUAL_SHIPPING_DAYS_COL,
    RAW_SCHEDULED_SHIPPING_DAYS_COL,
    TARGET_COLUMN,
    compute_delay_days,
    drop_leakage_columns,
    engineer_features,
    load_raw_data,
    run_pipeline,
    split_chronologically,
)

# Skip tests that require the raw DataCo CSV if it's not available (e.g., in CI)
RAW_DATA_PATH = Path("data/raw/DataCoSupplyChainDataset.csv")
skip_if_no_raw_data = pytest.mark.skipif(
    not RAW_DATA_PATH.exists(),
    reason="Raw DataCo CSV not available in CI",
)


@pytest.fixture(scope="session")
def raw_data_path() -> Path:
    """Path to the raw data file."""
    return RAW_DATA_PATH


@pytest.fixture(scope="session")
def raw_df(raw_data_path: Path) -> pd.DataFrame:
    """Load raw dataframe once per session."""
    return load_raw_data(raw_data_path)


@skip_if_no_raw_data
def test_load_raw_data(raw_df: pd.DataFrame) -> None:
    """Test that raw data loads correctly."""
    assert len(raw_df) > 0
    assert "Late_delivery_risk" in raw_df.columns
    assert "order date (DateOrders)" in raw_df.columns


def test_dropped_leakage_columns_constant_not_empty() -> None:
    """Test that the dropped leakage columns list is defined and non-empty."""
    assert len(DROPPED_LEAKAGE_COLUMNS) > 0
    # Check key leakage columns are present
    assert "Days for shipping (real)" in DROPPED_LEAKAGE_COLUMNS
    assert "Delivery Status" in DROPPED_LEAKAGE_COLUMNS
    assert "Customer Email" in DROPPED_LEAKAGE_COLUMNS
    assert "Customer Password" in DROPPED_LEAKAGE_COLUMNS
    assert "Customer Street" in DROPPED_LEAKAGE_COLUMNS
    assert "Customer Zipcode" in DROPPED_LEAKAGE_COLUMNS
    assert "Product Image" in DROPPED_LEAKAGE_COLUMNS
    assert "Order Id" in DROPPED_LEAKAGE_COLUMNS


@skip_if_no_raw_data
def test_no_leakage_columns_in_processed_features(raw_df: pd.DataFrame) -> None:
    """Test that no leakage columns exist in the processed feature set."""
    # Correct pipeline order: compute_delay_days -> drop_leakage_columns -> engineer_features
    df_with_delay = compute_delay_days(raw_df)
    df_clean = drop_leakage_columns(df_with_delay)
    df_features = engineer_features(df_clean)

    # Check that none of the dropped leakage columns remain
    for col in DROPPED_LEAKAGE_COLUMNS:
        assert col not in df_features.columns, f"Leakage column '{col}' found in processed features"

    # Check that target column is present with correct name
    assert TARGET_COLUMN in df_features.columns

    # Check that all expected feature columns are present
    for col in FEATURE_COLUMNS:
        assert col in df_features.columns, f"Expected feature column '{col}' missing"

    # Check that delay_days is present as extra target (not a feature)
    assert DELAY_DAYS_COL in df_features.columns
    assert DELAY_DAYS_COL not in FEATURE_COLUMNS

    # Check that order_datetime is present for splitting
    assert "order_datetime" in df_features.columns


@skip_if_no_raw_data
def test_chronological_split_ordering(raw_df: pd.DataFrame) -> None:
    """Test that train/val/test dates are strictly ordered with zero overlap."""
    # Correct pipeline order: compute_delay_days -> drop_leakage_columns -> engineer_features
    df_with_delay = compute_delay_days(raw_df)
    df_clean = drop_leakage_columns(df_with_delay)
    df_features = engineer_features(df_clean)

    train_df, val_df, test_df = split_chronologically(df_features)

    # Check strict chronological ordering (no overlap)
    train_max = train_df["order_datetime"].max()
    val_min = val_df["order_datetime"].min()
    val_max = val_df["order_datetime"].max()
    test_min = test_df["order_datetime"].min()

    assert train_max <= val_min, f"Train/val overlap: train_max={train_max} > val_min={val_min}"
    assert val_max <= test_min, f"Val/test overlap: val_max={val_max} > test_min={test_min}"

    # Check all splits are non-empty
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0

    # Check approximate split ratios (70/15/15)
    total = len(train_df) + len(val_df) + len(test_df)
    assert abs(len(train_df) / total - 0.70) < 0.02
    assert abs(len(val_df) / total - 0.15) < 0.02
    assert abs(len(test_df) / total - 0.15) < 0.02

    # Verify delay_days is present in all splits
    assert DELAY_DAYS_COL in train_df.columns
    assert DELAY_DAYS_COL in val_df.columns
    assert DELAY_DAYS_COL in test_df.columns


@skip_if_no_raw_data
def test_output_parquet_files_load_cleanly(tmp_path: Path) -> None:
    """Test that output parquet files load cleanly."""
    # Run pipeline with temporary output directory
    train_df, val_df, test_df = run_pipeline(output_dir=tmp_path)

    # Verify files exist
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()

    # Load and verify
    train_loaded = pd.read_parquet(train_path)
    val_loaded = pd.read_parquet(val_path)
    test_loaded = pd.read_parquet(test_path)

    # Check row counts match
    assert len(train_loaded) == len(train_df)
    assert len(val_loaded) == len(val_df)
    assert len(test_loaded) == len(test_df)

    # Check columns match
    assert list(train_loaded.columns) == list(train_df.columns)
    assert list(val_loaded.columns) == list(val_df.columns)
    assert list(test_loaded.columns) == list(test_df.columns)

    # Check no leakage columns in loaded data
    all_cols = set(train_loaded.columns) | set(val_loaded.columns) | set(test_loaded.columns)
    for col in DROPPED_LEAKAGE_COLUMNS:
        assert col not in all_cols, f"Leakage column '{col}' found in loaded parquet"

    # Check target column exists
    assert TARGET_COLUMN in train_loaded.columns
    assert TARGET_COLUMN in val_loaded.columns
    assert TARGET_COLUMN in test_loaded.columns

    # Check all feature columns exist
    for col in FEATURE_COLUMNS:
        assert col in train_loaded.columns
        assert col in val_loaded.columns
        assert col in test_loaded.columns


@skip_if_no_raw_data
def test_feature_engineering_values(raw_df: pd.DataFrame) -> None:
    """Test that engineered features have valid values."""
    # Correct pipeline order: compute_delay_days -> drop_leakage_columns -> engineer_features
    df_with_delay = compute_delay_days(raw_df)
    df_clean = drop_leakage_columns(df_with_delay)
    df_features = engineer_features(df_clean)

    # Check time features are in valid ranges
    assert df_features["order_month"].between(1, 12).all()
    assert df_features["order_day_of_week"].between(0, 6).all()
    assert df_features["order_hour"].between(0, 23).all()

    # Check target is binary
    assert set(df_features[TARGET_COLUMN].unique()).issubset({0, 1})

    # Check scheduled_shipping_days is non-negative
    assert (df_features["scheduled_shipping_days"] >= 0).all()

    # Check quantity is positive
    assert (df_features["quantity"] > 0).all()

    # Check sales is non-negative
    assert (df_features["sales"] >= 0).all()

    # Check discount rate is between 0 and 1
    assert df_features["discount_rate"].between(0, 1).all()

    # Check delay_days is present and numeric
    assert DELAY_DAYS_COL in df_features.columns
    assert pd.api.types.is_numeric_dtype(df_features[DELAY_DAYS_COL])


def test_split_chronologically_fractions_validation() -> None:
    """Test that split_chronologically validates fractions."""
    df = pd.DataFrame({"order_datetime": pd.date_range("2020-01-01", periods=100, freq="h")})

    with pytest.raises(ValueError, match="Fractions must sum to 1.0"):
        split_chronologically(df, train_frac=0.5, val_frac=0.2, test_frac=0.2)  # sums to 0.9


@skip_if_no_raw_data
def test_run_pipeline_creates_expected_output(raw_data_path: Path, tmp_path: Path) -> None:
    """Test that run_pipeline creates all expected outputs."""
    train_df, val_df, test_df = run_pipeline(raw_data_path=raw_data_path, output_dir=tmp_path)

    # Verify all three dataframes returned
    assert isinstance(train_df, pd.DataFrame)
    assert isinstance(val_df, pd.DataFrame)
    assert isinstance(test_df, pd.DataFrame)

    # Verify files created
    assert (tmp_path / "train.parquet").exists()
    assert (tmp_path / "val.parquet").exists()
    assert (tmp_path / "test.parquet").exists()

    # Verify no overlap in dates
    train_max = train_df["order_datetime"].max()
    val_min = val_df["order_datetime"].min()
    val_max = val_df["order_datetime"].max()
    test_min = test_df["order_datetime"].min()

    assert train_max <= val_min
    assert val_max <= test_min


@skip_if_no_raw_data
def test_delay_days_not_in_feature_columns(raw_df: pd.DataFrame) -> None:
    """Test that delay_days is an extra target column, NOT a feature (leakage prevention)."""
    # delay_days should be in EXTRA_TARGET_COLUMNS but NOT in FEATURE_COLUMNS
    assert DELAY_DAYS_COL in EXTRA_TARGET_COLUMNS
    assert DELAY_DAYS_COL not in FEATURE_COLUMNS

    # Verify it's present in processed data after full pipeline
    df_with_delay = compute_delay_days(raw_df)
    df_clean = drop_leakage_columns(df_with_delay)
    df_features = engineer_features(df_clean)

    # delay_days should be in the final dataframe as an extra target
    assert DELAY_DAYS_COL in df_features.columns
    # But NOT in FEATURE_COLUMNS (which is used for model training)
    assert DELAY_DAYS_COL not in FEATURE_COLUMNS


@skip_if_no_raw_data
def test_compute_delay_days_from_raw_columns(raw_df: pd.DataFrame) -> None:
    """Test that delay_days is computed correctly from raw columns before dropping."""
    # Raw columns should exist
    assert RAW_ACTUAL_SHIPPING_DAYS_COL in raw_df.columns
    assert RAW_SCHEDULED_SHIPPING_DAYS_COL in raw_df.columns

    # Compute delay_days
    df_with_delay = compute_delay_days(raw_df)

    # Check delay_days column exists
    assert DELAY_DAYS_COL in df_with_delay.columns

    # Check values are computed as actual - scheduled
    expected_delay = pd.to_numeric(
        raw_df[RAW_ACTUAL_SHIPPING_DAYS_COL], errors="coerce"
    ) - pd.to_numeric(raw_df[RAW_SCHEDULED_SHIPPING_DAYS_COL], errors="coerce")
    pd.testing.assert_series_equal(
        df_with_delay[DELAY_DAYS_COL].reset_index(drop=True),
        expected_delay.reset_index(drop=True),
        check_names=False,
    )

    # Original raw columns should still exist (not dropped yet)
    assert RAW_ACTUAL_SHIPPING_DAYS_COL in df_with_delay.columns
    assert RAW_SCHEDULED_SHIPPING_DAYS_COL in df_with_delay.columns


@skip_if_no_raw_data
def test_delay_days_in_parquet_output(raw_data_path: Path, tmp_path: Path) -> None:
    """Test that delay_days is saved as extra target column in parquet files."""
    train_df, val_df, test_df = run_pipeline(raw_data_path=raw_data_path, output_dir=tmp_path)

    # Check delay_days column exists in all splits
    assert DELAY_DAYS_COL in train_df.columns
    assert DELAY_DAYS_COL in val_df.columns
    assert DELAY_DAYS_COL in test_df.columns

    # Check it's also in the saved parquet files
    train_loaded = pd.read_parquet(tmp_path / "train.parquet")
    val_loaded = pd.read_parquet(tmp_path / "val.parquet")
    test_loaded = pd.read_parquet(tmp_path / "test.parquet")

    assert DELAY_DAYS_COL in train_loaded.columns
    assert DELAY_DAYS_COL in val_loaded.columns
    assert DELAY_DAYS_COL in test_loaded.columns


@skip_if_no_raw_data
def test_compute_delay_stats_from_train_split(raw_data_path: Path, tmp_path: Path) -> None:
    """Test that delay_stats.json is computed from TRAIN split only and saved to models dir."""
    models_dir = tmp_path / "models"
    train_df, val_df, test_df = run_pipeline(
        raw_data_path=raw_data_path, output_dir=tmp_path, models_dir=models_dir
    )

    # Check delay_stats.json was created
    delay_stats_path = models_dir / "delay_stats.json"
    assert delay_stats_path.exists()

    # Load and verify structure
    with delay_stats_path.open() as f:
        stats = json.load(f)

    # Stats should be a dict mapping shipping_mode -> mean delay_days for late orders
    assert isinstance(stats, dict)
    for mode, mean_delay in stats.items():
        assert isinstance(mode, str)
        assert isinstance(mean_delay, (int, float))
        assert mean_delay >= 0

    # Verify stats match manual computation from train_df
    late_train = train_df[train_df[TARGET_COLUMN] == 1]
    if not late_train.empty:
        manual_stats = late_train.groupby("shipping_mode")[DELAY_DAYS_COL].mean().round(2).to_dict()
        assert stats == manual_stats
