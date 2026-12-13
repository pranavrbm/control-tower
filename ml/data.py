"""Data loading and preprocessing pipeline for the supply chain control tower.

This module handles loading the raw DataCo supply chain dataset, dropping leakage columns,
engineering order-time features, and splitting data chronologically into train/validation/test sets.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Final

import pandas as pd

log = logging.getLogger(__name__)

__all__ = [
    "FRACTION_EPSILON",
    "RAW_TARGET_COL",
    "RAW_ORDER_DATE_COL",
    "RAW_SHIPPING_DATE_COL",
    "RAW_ACTUAL_SHIPPING_DAYS_COL",
    "RAW_SCHEDULED_SHIPPING_DAYS_COL",
    "RAW_SHIPPING_MODE_COL",
    "DELAY_DAYS_COL",
    "DROPPED_LEAKAGE_COLUMNS",
    "KEPT_FEATURE_COLUMNS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "EXTRA_TARGET_COLUMNS",
    "load_raw_data",
    "drop_leakage_columns",
    "compute_delay_days",
    "engineer_features",
    "split_chronologically",
    "save_splits",
    "compute_delay_stats",
    "run_pipeline",
]

# Epsilon for float comparison
FRACTION_EPSILON: Final[float] = 1e-9

# Column names from the raw dataset
RAW_TARGET_COL: Final[str] = "Late_delivery_risk"
RAW_ORDER_DATE_COL: Final[str] = "order date (DateOrders)"
RAW_SHIPPING_DATE_COL: Final[str] = "shipping date (DateOrders)"
RAW_ACTUAL_SHIPPING_DAYS_COL: Final[str] = "Days for shipping (real)"
RAW_SCHEDULED_SHIPPING_DAYS_COL: Final[str] = "Days for shipment (scheduled)"
RAW_SHIPPING_MODE_COL: Final[str] = "Shipping Mode"

# Extra target column (not a feature) - computed from raw columns before dropping
DELAY_DAYS_COL: Final[str] = "delay_days"

# Columns to drop due to post-delivery leakage or PII/ID fields
DROPPED_LEAKAGE_COLUMNS: Final[list[str]] = [
    # Post-delivery actuals
    "Days for shipping (real)",
    "Delivery Status",
    "shipping date (DateOrders)",
    "Order Status",
    "Order Item Profit Ratio",
    "Order Item Total",
    "Order Profit Per Order",
    "Benefit per order",
    "Sales per customer",
    "Product Status",
    # PII / ID fields
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Id",
    "Customer Street",
    "Customer Zipcode",
    "Order Customer Id",
    "Order Id",
    "Order Item Id",
    "Order Item Cardprod Id",
    "Product Card Id",
    "Product Category Id",
    "Category Id",
    "Department Id",
    # Other identifiers / potentially leaky
    "Type",
    "Latitude",
    "Longitude",
    "Product Image",
    "Product Description",
    "Product Name",
    "Product Price",
    "Customer City",
    "Customer State",
    "Customer Segment",
    "Department Name",
    "Order City",
    "Order State",
    "Order Zipcode",
    # "Category Name" - KEEP for feature engineering (will become 'category')
]

# Features to keep / engineer (order-time only)
KEPT_FEATURE_COLUMNS: Final[list[str]] = [
    "Days for shipment (scheduled)",
    "Shipping Mode",
    "Market",
    "Order Region",
    "Order Country",
    "Order Item Quantity",
    "Sales",
    "Order Item Discount",
    "Order Item Discount Rate",
    # Target and date column (handled separately)
    RAW_TARGET_COL,
    RAW_ORDER_DATE_COL,
]

# Output feature names after engineering (delay_days is NOT a feature - it's an extra target)
FEATURE_COLUMNS: Final[list[str]] = [
    "scheduled_shipping_days",
    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "category",
    "quantity",
    "sales",
    "discount",
    "discount_rate",
    "order_month",
    "order_day_of_week",
    "order_hour",
]

TARGET_COLUMN: Final[str] = "late_delivery_risk"

# Extra target columns (available in processed parquet but NOT in FEATURE_COLUMNS)
EXTRA_TARGET_COLUMNS: Final[list[str]] = [DELAY_DAYS_COL]


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Load the raw DataCo supply chain dataset.

    Args:
        filepath: Path to the raw CSV file.

    Returns:
        DataFrame with raw data.
    """
    log.info("Loading raw data from %s", filepath)
    df = pd.read_csv(filepath, encoding="latin-1")
    log.info("Loaded %d rows, %d columns", len(df), len(df.columns))
    return df


def drop_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop post-delivery leakage columns and PII/ID fields.

    Args:
        df: Raw DataFrame.

    Returns:
        DataFrame with leakage columns removed.
    """
    # Only drop columns that actually exist in the dataframe
    cols_to_drop = [col for col in DROPPED_LEAKAGE_COLUMNS if col in df.columns]
    missing_cols = set(DROPPED_LEAKAGE_COLUMNS) - set(cols_to_drop)
    if missing_cols:
        log.warning("Columns not found in dataframe (already dropped or renamed): %s", missing_cols)

    df_clean = df.drop(columns=cols_to_drop)
    log.info("Dropped %d leakage/PII columns: %s", len(cols_to_drop), cols_to_drop)
    return df_clean


def compute_delay_days(df: pd.DataFrame) -> pd.DataFrame:
    """Compute delay_days = actual shipping days - scheduled shipping days from raw columns.

    This must be called BEFORE dropping leakage columns, as it uses raw columns
    that are later dropped.

    Args:
        df: Raw DataFrame with "Days for shipping (real)" and "Days for shipment (scheduled)" columns.

    Returns:
        DataFrame with added 'delay_days' column.
    """
    df = df.copy()

    # Both columns should exist in raw data
    if RAW_ACTUAL_SHIPPING_DAYS_COL not in df.columns:
        raise ValueError(f"Required column '{RAW_ACTUAL_SHIPPING_DAYS_COL}' not found in raw data")
    if RAW_SCHEDULED_SHIPPING_DAYS_COL not in df.columns:
        raise ValueError(
            f"Required column '{RAW_SCHEDULED_SHIPPING_DAYS_COL}' not found in raw data"
        )

    # Compute delay days: actual - scheduled
    df[DELAY_DAYS_COL] = pd.to_numeric(
        df[RAW_ACTUAL_SHIPPING_DAYS_COL], errors="coerce"
    ) - pd.to_numeric(df[RAW_SCHEDULED_SHIPPING_DAYS_COL], errors="coerce")

    # Log statistics
    valid_delays = df[DELAY_DAYS_COL].dropna()
    log.info(
        "Computed delay_days: mean=%.2f, median=%.2f, min=%.2f, max=%.2f, nulls=%d",
        valid_delays.mean(),
        valid_delays.median(),
        valid_delays.min(),
        valid_delays.max(),
        df[DELAY_DAYS_COL].isna().sum(),
    )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer order-time features from the cleaned data.

    Args:
        df: DataFrame after dropping leakage columns (but WITH delay_days column already computed).

    Returns:
        DataFrame with engineered features + delay_days as extra target column.
    """
    df = df.copy()

    # Parse order date
    df["order_datetime"] = pd.to_datetime(df[RAW_ORDER_DATE_COL], format="mixed")

    # Extract time features
    df["order_month"] = df["order_datetime"].dt.month
    df["order_day_of_week"] = df["order_datetime"].dt.dayofweek  # Monday=0
    df["order_hour"] = df["order_datetime"].dt.hour

    # Rename columns to standardized names
    column_mapping = {
        "Days for shipment (scheduled)": "scheduled_shipping_days",
        "Shipping Mode": "shipping_mode",
        "Market": "market",
        "Order Region": "order_region",
        "Order Country": "order_country",
        "Category Name": "category",
        "Order Item Quantity": "quantity",
        "Sales": "sales",
        "Order Item Discount": "discount",
        "Order Item Discount Rate": "discount_rate",
        RAW_TARGET_COL: TARGET_COLUMN,
    }

    df = df.rename(columns=column_mapping)

    # Select final feature columns + targets + order_datetime for splitting
    # delay_days is an EXTRA target column, NOT a feature
    final_cols = FEATURE_COLUMNS + [TARGET_COLUMN, DELAY_DAYS_COL, "order_datetime"]
    df_final = df[final_cols].copy()

    log.info("Engineered features: %s", FEATURE_COLUMNS)
    log.info("Extra target columns: %s", EXTRA_TARGET_COLUMNS)
    log.info("Final shape: %s", df_final.shape)
    return df_final


def split_chronologically(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically by order date.

    Args:
        df: DataFrame with 'order_datetime' column.
        train_frac: Fraction for training set.
        val_frac: Fraction for validation set.
        test_frac: Fraction for test set.

    Returns:
        Tuple of (train_df, val_df, test_df) sorted by order_datetime.
    """
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > FRACTION_EPSILON:
        raise ValueError(f"Fractions must sum to 1.0, got {total}")

    # Sort by order datetime
    df_sorted = df.sort_values("order_datetime").reset_index(drop=True)

    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()

    # Verify no date overlap
    train_max = train_df["order_datetime"].max()
    val_min = val_df["order_datetime"].min()
    val_max = val_df["order_datetime"].max()
    test_min = test_df["order_datetime"].min()

    if not (train_max <= val_min):
        raise ValueError(f"Train/val date overlap: train_max={train_max}, val_min={val_min}")
    if not (val_max <= test_min):
        raise ValueError(f"Val/test date overlap: val_max={val_max}, test_min={test_min}")

    log.info(
        "Chronological split: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%)",
        len(train_df),
        len(train_df) / n * 100,
        len(val_df),
        len(val_df) / n * 100,
        len(test_df),
        len(test_df) / n * 100,
    )
    log.info(
        "Date ranges: train=[%s, %s], val=[%s, %s], test=[%s, %s]",
        train_df["order_datetime"].min(),
        train_df["order_datetime"].max(),
        val_df["order_datetime"].min(),
        val_df["order_datetime"].max(),
        test_df["order_datetime"].min(),
        test_df["order_datetime"].max(),
    )
    log.info(
        "Late rates: train=%.3f, val=%.3f, test=%.3f",
        train_df[TARGET_COLUMN].mean(),
        val_df[TARGET_COLUMN].mean(),
        test_df[TARGET_COLUMN].mean(),
    )

    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save train/validation/test splits as parquet files.

    Args:
        train_df: Training DataFrame.
        val_df: Validation DataFrame.
        test_df: Test DataFrame.
        output_dir: Directory to save parquet files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    test_path = output_dir / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    log.info("Saved train to %s (%d rows)", train_path, len(train_df))
    log.info("Saved val to %s (%d rows)", val_path, len(val_df))
    log.info("Saved test to %s (%d rows)", test_path, len(test_df))


def compute_delay_stats(train_df: pd.DataFrame, output_path: Path) -> dict[str, float]:
    """Compute mean delay_days of late orders by shipping_mode from TRAIN split.

    Args:
        train_df: Training DataFrame with delay_days, late_delivery_risk, and shipping_mode columns.
        output_path: Path to save the JSON file.

    Returns:
        Dictionary mapping shipping_mode to mean delay_days for late orders.
    """
    # Filter to late orders only
    late_orders = train_df[train_df[TARGET_COLUMN] == 1]

    if late_orders.empty:
        log.warning("No late orders in training set; delay_stats will be empty")
        stats = {}
    else:
        # Group by shipping_mode and compute mean delay_days
        stats_series = late_orders.groupby("shipping_mode")[DELAY_DAYS_COL].mean()
        stats = stats_series.round(2).to_dict()

    log.info("Delay stats (mean delay_days for late orders by shipping_mode): %s", stats)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to JSON
    with output_path.open("w") as f:
        json.dump(stats, f, indent=2)

    log.info("Saved delay stats to %s", output_path)
    return stats


def run_pipeline(
    raw_data_path: Path = Path("data/raw/DataCoSupplyChainDataset.csv"),
    output_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full data preprocessing pipeline.

    Args:
        raw_data_path: Path to raw CSV file.
        output_dir: Directory to save processed parquet files.
        models_dir: Directory to save delay_stats.json.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    log.info("Starting data preprocessing pipeline")
    log.info("Raw data: %s", raw_data_path)
    log.info("Output dir: %s", output_dir)
    log.info("Models dir: %s", models_dir)

    # Load raw data
    df = load_raw_data(raw_data_path)

    # Compute delay_days from raw columns BEFORE dropping them
    df = compute_delay_days(df)

    # Drop leakage columns
    df = drop_leakage_columns(df)

    # Engineer features (includes delay_days as extra target column)
    df = engineer_features(df)

    # Split chronologically
    train_df, val_df, test_df = split_chronologically(df)

    # Compute and save delay stats from TRAIN split only
    delay_stats_path = models_dir / "delay_stats.json"
    compute_delay_stats(train_df, delay_stats_path)

    # Save splits
    save_splits(train_df, val_df, test_df, output_dir)

    log.info("Data preprocessing pipeline completed successfully")
    return train_df, val_df, test_df


if __name__ == "__main__":
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    try:
        run_pipeline()
    except Exception:
        log.exception("Pipeline failed")
        sys.exit(1)
