"""Shared pieces of chapter 4's exercises: the world, the planted label noise, the schema."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, features, make_world
from sklearn.model_selection import StratifiedKFold

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)


def world():
    w = make_world(seed=0)
    return w, w.orders, features(w.orders)


def noisy_labels(w, flip_rate=0.01, team=True):
    """Chapter 4's noisy labels: chargebacks known on day 300, the review team's week, random flips."""
    o = w.orders
    label = w.labels_known_at(300).to_numpy()
    week = (o.day.between(150, 156) & (o.category == "digital")).to_numpy() & team
    flip = np.random.default_rng(0).random(len(o)) < flip_rate
    noisy = label.copy()
    noisy[week] = 1
    noisy[flip] = 1 - noisy[flip]
    kind = np.select([flip, week & (label == 0), label != o.is_fraud.to_numpy()],
                     ["random flip", "review team", "chargeback error"], "correct")
    return noisy, kind


def out_of_fold(X, y):
    p1 = np.zeros(len(y))
    for fit, held in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y):
        model = lgb.LGBMClassifier(**PARAMS).fit(X.iloc[fit], y[fit])
        p1[held] = model.predict_proba(X.iloc[held])[:, 1]
    return p1


def confident_flags(p1, y):
    """Labels off the diagonal of the confident joint (chapter 4, s08 and s09)."""
    probs = np.column_stack([1 - p1, p1])
    t = np.array([probs[y == j, j].mean() for j in (0, 1)])
    above = probs >= t
    guess = np.where(above.all(axis=1), probs.argmax(axis=1), np.where(above[:, 1], 1, 0))
    guess[~above.any(axis=1)] = -1
    return (guess >= 0) & (guess != y)


def infer_schema(frame):
    schema = {}
    for c in FEATURES:
        s = frame[c]
        rule = {"dtype": str(s.dtype), "max_null": round(float(s.isna().mean()) + 0.001, 3)}
        if s.dtype == object:
            rule["values"] = sorted(s.dropna().unique())
        else:
            rule["min"], rule["max"] = float(s.min()), float(s.max())
        schema[c] = rule
    for c in ("account_age_days", "card_age_days"):
        schema[c].update(min=0.0, max=float("inf"))
    return schema


def validate(frame, schema):
    problems = []
    for c, rule in schema.items():
        s = frame[c]
        if str(s.dtype) != rule["dtype"]:
            problems.append(f"{c}: type {s.dtype}, expected {rule['dtype']}")
        if s.isna().mean() > rule["max_null"]:
            problems.append(f"{c}: {s.isna().mean():.1%} missing")
        if "values" in rule and not set(s.dropna()) <= set(rule["values"]):
            problems.append(f"{c}: unknown values {sorted(set(s.dropna()) - set(rule['values']))}")
        if "min" in rule and (s.min() < rule["min"] or s.max() > rule["max"]):
            problems.append(f"{c}: range [{s.min():g}, {s.max():g}] outside "
                            f"[{rule['min']:g}, {rule['max']:g}]")
    return problems


__all__ = ["PARAMS", "world", "noisy_labels", "out_of_fold", "confident_flags",
           "infer_schema", "validate", "pd"]
