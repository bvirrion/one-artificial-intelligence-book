import pandas as pd


def load_accounts(source):
    df = pd.read_csv(
        source,
        na_values=["?", "n/a"],  # added to pandas's own list, which has ""
        thousands=",",
        parse_dates=["signup"],
        dtype={"plan": "category", "visits": "Int64"},
    )
    return df, df.isna().sum()
