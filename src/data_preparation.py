"""Step 1: turn the Week 1 cleaned shipment lines into monthly demand series."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "cleaned_logistics_data.csv"
WEEK1_PATH = ROOT.parent / "Week-1-Logistics-Data-Cleaning" / "output" / "cleaned_logistics_data.csv"
OUTPUT = ROOT / "output"
FIGURES = ROOT / "figures"
START, END = "2007-01-01", "2015-08-01"      # first and last month used for modelling
DATE_COLUMNS = ["pq_first_sent_to_client_date", "po_sent_to_vendor_date",
                "scheduled_delivery_date", "delivered_to_client_date", "delivery_recorded_date"]
TARGET = "value_musd"
TARGET_LABELS = {"value_musd": "Delivered order value (USD million)",
                 "quantity_m": "Delivered quantity (million packs)",
                 "lines": "Delivered shipment lines",
                 "arv_value_musd": "ARV order value (USD million)",
                 "rdc_value_musd": "Value supplied from RDC (USD million)"}


def load_lines():
    """Read the Week 1 cleaned file (copying it from the Week 1 folder if needed)."""
    if not DATA_PATH.exists():
        if not WEEK1_PATH.exists():
            raise FileNotFoundError("Run the Week 1 project first, or copy "
                                    f"cleaned_logistics_data.csv to {DATA_PATH}")
        DATA_PATH.parent.mkdir(exist_ok=True)
        shutil.copy(WEEK1_PATH, DATA_PATH)
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig", parse_dates=DATE_COLUMNS)


def monthly(df, date_column, values):
    """Sum 'values' (dict name -> (column, row filter)) by calendar month of date_column."""
    month = df[date_column].dt.to_period("M").dt.to_timestamp()
    out = {}
    for name, (column, mask) in values.items():
        rows = df if mask is None else df[mask]
        series = rows[column].groupby(month[rows.index]).sum() if column else \
            rows.groupby(month[rows.index]).size()
        out[name] = series
    return pd.DataFrame(out)


def build_monthly_table(df):
    """One row per delivery month, with the demand targets and some activity measures."""
    delivered = monthly(df, "delivered_to_client_date", {
        "value": ("line_item_value", None), "quantity": ("line_item_quantity", None),
        "lines": (None, None),
        "arv_value": ("line_item_value", df["product_group"] == "ARV"),
        "rdc_value": ("line_item_value", df["fulfill_via"] == "From RDC")})
    table = pd.DataFrame(index=pd.date_range(START, END, freq="MS"))
    table = table.join(delivered).fillna(0.0)
    table["value_musd"] = table["value"] / 1e6
    table["quantity_m"] = table["quantity"] / 1e6
    table["arv_value_musd"] = table["arv_value"] / 1e6
    table["rdc_value_musd"] = table["rdc_value"] / 1e6
    table["avg_line_value_k"] = table["value"] / table["lines"].where(table["lines"] > 0) / 1e3
    # Early-warning series: value first quoted to the client / sent to vendor, by that month
    pq = monthly(df, "pq_first_sent_to_client_date", {"x": ("line_item_value", None)})["x"] / 1e6
    po = monthly(df, "po_sent_to_vendor_date", {"x": ("line_item_value", None)})["x"] / 1e6
    table["pq_value_musd"] = pq.reindex(table.index).fillna(0.0)
    table["po_value_musd"] = po.reindex(table.index).fillna(0.0)
    return table.drop(columns=["value", "quantity", "arv_value", "rdc_value"])


def main():
    OUTPUT.mkdir(exist_ok=True)
    df = load_lines()
    table = build_monthly_table(df)
    table.index.name = "month"
    table.round(4).to_csv(OUTPUT / "monthly_demand.csv")
    month = df["delivered_to_client_date"].dt.to_period("M").dt.to_timestamp()
    before = int((month < START).sum())
    after = int((month > END).sum())
    audit = [
        f"Shipment lines in cleaned file: {len(df):,}",
        f"Delivery dates run from {df['delivered_to_client_date'].min().date()} to "
        f"{df['delivered_to_client_date'].max().date()}",
        f"Lines delivered before {START[:7]} (ramp-up years, excluded): {before:,}",
        f"Lines delivered after {END[:7]} (incomplete final month, excluded): {after:,}",
        f"Months in the modelling series: {len(table)} ({START[:7]} to {END[:7]})",
        f"Months with zero deliveries: {int((table['lines'] == 0).sum())}",
        f"Lines used: {int(table['lines'].sum()):,}",
        "", table[["value_musd", "quantity_m", "lines"]].describe().round(2).to_string(),
        "", "Last six months:", table[["value_musd", "quantity_m", "lines"]].tail(6).round(2).to_string()]
    text = "\n".join(audit)
    print(text)
    (OUTPUT / "series_audit.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
