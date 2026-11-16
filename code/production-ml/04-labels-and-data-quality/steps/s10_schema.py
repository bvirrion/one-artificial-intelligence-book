import pandas as pd
from lab.shopworld import FEATURES, make_world


def infer_schema(frame: pd.DataFrame) -> dict:
    """Types, ranges, allowed values and null rates, for a person to review."""
    schema = {}
    for c in FEATURES:
        s = frame[c]
        null = round(float(s.isna().mean()) + 0.001, 3)
        rule = {"dtype": str(s.dtype), "max_null": null}
        if s.dtype == object:
            rule["values"] = sorted(s.dropna().unique())
        else:
            rule["min"], rule["max"] = float(s.min()), float(s.max())
        schema[c] = rule
    return schema


o = make_world(seed=0).orders
schema = infer_schema(o[o.day < 240])
print("inferred:", schema["account_age_days"])
print("orders placed before their account existed:", (o.account_age_days < 0).sum())
