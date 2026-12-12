import pandas as pd

# Load both CSV files
scms_path = "data/raw/SCMS_Delivery_History_Dataset.csv"
pricing_path = "data/raw/Supply_Chain_Shipment_Pricing_Data.csv"

scms = pd.read_csv(scms_path, encoding="latin-1")
pricing = pd.read_csv(pricing_path, encoding="latin-1")

def analyze_df(df, name):
    print(f"\n{'='*80}")
    print(f"FILE: {name}")
    print(f"{'='*80}")

    # Shape
    print(f"\nShape: {df.shape}")

    # Column info
    print(f"\nColumns ({len(df.columns)}):")
    for col in df.columns:
        dtype = df[col].dtype
        missing = df[col].isna().sum()
        print(f"  {col}: dtype={dtype}, missing={missing}")

    # Shipment mode column value counts
    shipment_mode_cols = [c for c in df.columns if 'shipment' in c.lower() and 'mode' in c.lower()]
    if not shipment_mode_cols:
        shipment_mode_cols = [c for c in df.columns if 'mode' in c.lower()]
    for col in shipment_mode_cols:
        print(f"\nValue counts for '{col}':")
        print(df[col].value_counts(dropna=False).head(20))

    # Freight/Cost columns
    freight_cost_cols = [c for c in df.columns if 'freight' in c.lower() or 'cost' in c.lower()]
    for col in freight_cost_cols:
        print(f"\n10 sample values for '{col}':")
        sample = df[col].dropna().head(10)
        for v in sample:
            print(f"  {v}")

    # Numeric freight cost rows
    for col in freight_cost_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_count = df[col].notna().sum()
            print(f"\nRows with numeric freight cost in '{col}': {numeric_count}")

    # Scheduled and delivered dates
    date_cols = [c for c in df.columns if 'date' in c.lower()]
    scheduled_cols = [c for c in date_cols if 'schedule' in c.lower() or 'plan' in c.lower()]
    delivered_cols = [c for c in date_cols if 'deliver' in c.lower() or 'actual' in c.lower()]

    print(f"\nDate columns: {date_cols}")
    print(f"Scheduled-like: {scheduled_cols}")
    print(f"Delivered-like: {delivered_cols}")

    for s_col in scheduled_cols:
        for d_col in delivered_cols:
            # Try to parse dates
            try:
                s_parsed = pd.to_datetime(df[s_col], errors='coerce')
                d_parsed = pd.to_datetime(df[d_col], errors='coerce')
                both_valid = s_parsed.notna() & d_parsed.notna()
                print(f"\nRows with both '{s_col}' and '{d_col}': {both_valid.sum()}")
                if both_valid.any():
                    print(f"  Scheduled range: {s_parsed[both_valid].min()} to {s_parsed[both_valid].max()}")
                    print(f"  Delivered range: {d_parsed[both_valid].min()} to {d_parsed[both_valid].max()}")
                    delay = (d_parsed - s_parsed).dt.days
                    print(f"  Delay range (days): {delay[both_valid].min()} to {delay[both_valid].max()}")
            except Exception as e:
                print(f"  Error parsing dates: {e}")

analyze_df(scms, "SCMS_Delivery_History_Dataset.csv")
analyze_df(pricing, "Supply_Chain_Shipment_Pricing_Data.csv")
