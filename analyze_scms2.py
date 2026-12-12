import pandas as pd

# Load both CSV files
scms_path = "data/raw/SCMS_Delivery_History_Dataset.csv"
pricing_path = "data/raw/Supply_Chain_Shipment_Pricing_Data.csv"

scms = pd.read_csv(scms_path, encoding="latin-1")
pricing = pd.read_csv(pricing_path, encoding="latin-1")

def analyze_freight_numeric(df, name):
    print(f"\n{'='*80}")
    print(f"FREIGHT COST ANALYSIS: {name}")
    print(f"{'='*80}")

    # Convert freight cost to numeric
    fc = pd.to_numeric(df['freight cost (usd)'], errors='coerce')
    numeric_count = fc.notna().sum()
    print(f"\nRows with numeric freight cost: {numeric_count} / {len(df)} ({numeric_count/len(df)*100:.1f}%)")

    # Non-numeric samples
    non_numeric = df.loc[fc.isna(), 'freight cost (usd)'].unique()
    print("\nNon-numeric freight cost values (unique):")
    for v in non_numeric[:20]:
        print(f"  {v}")

    # Freight cost as share of line item value
    li_val = df['line item value']
    valid_both = fc.notna() & li_val.notna() & (li_val != 0)
    if valid_both.any():
        share = fc[valid_both] / li_val[valid_both]
        print("\nFreight cost as share of line item value (rows with both numeric):")
        print(f"  Count: {valid_both.sum()}")
        print(f"  Mean: {share.mean():.4f}")
        print(f"  Median: {share.median():.4f}")
        print(f"  Min: {share.min():.4f}")
        print(f"  Max: {share.max():.4f}")
        print(f"  Std: {share.std():.4f}")

    # Delivery delay by shipment mode
    print("\nDelivery delay by shipment mode:")
    s_date = pd.to_datetime(df['scheduled delivery date'], errors='coerce')
    d_date = pd.to_datetime(df['delivered to client date'], errors='coerce')
    delay = (d_date - s_date).dt.days

    for mode in df['shipment mode'].dropna().unique():
        mask = df['shipment mode'] == mode
        mode_delay = delay[mask]
        valid = mode_delay.notna()
        if valid.any():
            print(f"  {mode}: n={valid.sum()}, mean={mode_delay[valid].mean():.1f}, median={mode_delay[valid].median():.1f}, min={mode_delay[valid].min()}, max={mode_delay[valid].max()}")

    # Vendor on-time rate
    print("\nVendor on-time rate (delivered <= scheduled):")
    on_time = d_date <= s_date
    valid_dates = s_date.notna() & d_date.notna()
    print(f"  Overall: {on_time[valid_dates].sum()} / {valid_dates.sum()} = {on_time[valid_dates].mean():.3f}")

    for vendor in df['vendor'].unique()[:20]:  # Top 20 vendors
        mask = df['vendor'] == vendor
        v_on_time = on_time[mask & valid_dates]
        v_valid = valid_dates[mask]
        if v_valid.sum() >= 5:  # At least 5 shipments
            print(f"  {vendor}: {v_on_time.sum()} / {v_valid.sum()} = {v_on_time.mean():.3f} (n={v_valid.sum()})")

analyze_freight_numeric(scms, "SCMS_Delivery_History_Dataset.csv")
analyze_freight_numeric(pricing, "Supply_Chain_Shipment_Pricing_Data.csv")
