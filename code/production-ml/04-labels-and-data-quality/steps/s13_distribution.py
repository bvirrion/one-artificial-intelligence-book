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


def validate(frame: pd.DataFrame, schema: dict) -> list:
    """Every way a batch breaks the schema; an empty list means it may be used."""
    problems = []
    for c, rule in schema.items():
        s = frame[c]
        if str(s.dtype) != rule["dtype"]:
            problems.append(f"{c}: type {s.dtype}, expected {rule['dtype']}")
        if s.isna().mean() > rule["max_null"]:
            problems.append(f"{c}: {s.isna().mean():.1%} missing")
        if "values" in rule and not set(s.dropna()) <= set(rule["values"]):
            new = sorted(set(s.dropna()) - set(rule["values"]))
            problems.append(f"{c}: unknown values {new}")
        if "min" in rule and (s.min() < rule["min"] or s.max() > rule["max"]):
            problems.append(f"{c}: range [{s.min():g}, {s.max():g}] outside "
                            f"[{rule['min']:g}, {rule['max']:g}]")
    return problems


o = make_world(seed=0).orders
schema = infer_schema(o[o.day < 240])
for c in ("account_age_days", "card_age_days"):  # reviewed: ages grow, never negative
    schema[c].update(min=0.0, max=float("inf"))
base = o[o.day < 240].category.value_counts(normalize=True)
for d in (300, 358):  # an ordinary day, and the busiest day before the holiday
    day = o[o.day == d]
    shares = day.category.value_counts(normalize=True)
    print(f"day {d}: {validate(day, schema) or 'valid'}; {len(day):,} orders; digital "
          f"{shares['digital']:.1%} (training {base['digital']:.1%})")
