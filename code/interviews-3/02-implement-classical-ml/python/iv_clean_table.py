import numpy as np
import pandas as pd


def clean_customers(raw):
    """Normalise the text, coerce the numbers and dates, keep each customer's
    latest row. Also returns how many fees were unreadable."""
    df = raw.assign(
        customer=raw["customer"].str.strip().str.upper(),
        plan=raw["plan"].str.strip().str.lower().replace("", np.nan),
        fee=pd.to_numeric(raw["fee"], errors="coerce"),
        updated=pd.to_datetime(raw["updated"], format="%Y-%m-%d"),
    )
    unreadable = int((df["fee"].isna() & raw["fee"].notna()).sum())
    df = df.sort_values("updated", kind="stable")
    df = df.drop_duplicates("customer", keep="last")
    return df.sort_values("customer").reset_index(drop=True), unreadable
