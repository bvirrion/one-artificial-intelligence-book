"""Generated records for ch. 27: three made-up hospitals, a made-up condition, and the way
each hospital decides whom to test. Nothing here is real patient data or medical knowledge:
every number is a parameter of this file, chosen to plant the effects the chapter measures.

    SITES: each site's parameters, printed by s01
    records(site, n, seed, year=1, policy=None, flag=None) -> dict of arrays, one row per
        visit of n patients (1 to 4 visits each): what a hospital's database would hold,
        plus the hidden truth `ill`. The condition is recorded (`label`) only if tested.
    FEATURES: the columns a model may read; matrix(r, features) -> (visits, k) array
    join(*records) -> one dict
"""
import numpy as np

SITES = {   # age mean, severity mean, testing: intercept and slope on symptoms, glucose unit
    "A": {"age": 58, "severity": 0.2, "test_a": 1.5, "test_b": 1.5, "unit": "mg/dL"},
    "B": {"age": 54, "severity": -0.3, "test_a": -1.5, "test_b": 1.5, "unit": "mmol/L"},
    "C": {"age": 50, "severity": -0.3, "test_a": -0.5, "test_b": 0.5, "unit": "mg/dL"},
}
FEATURES = ("age", "bmi", "symptoms", "glucose", "heart_rate")


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def records(site, n, seed, year=1, policy=None, flag=None):
    """`policy` replaces the site's testing (intercept, slope) this year; `flag`, a function
    of the records, marks visits an alert sent for testing: their intercept rises by 3."""
    p = SITES[site]
    rng = np.random.default_rng([seed, ord(site)])            # the patients: same every year
    age = np.clip(rng.normal(p["age"], 15, n), 18, 95).round()
    severity = rng.normal(p["severity"], 1, n)
    ill = rng.random(n) < _sigmoid(-2.6 + 0.9 * severity + 0.02 * (age - 55))
    base, bmi = rng.normal(0, 1, (n, 2)), rng.normal(27, 4, n).round(1)
    rng = np.random.default_rng([seed, ord(site), year])      # this year's visits
    i = np.repeat(np.arange(n), rng.integers(1, 5, n))
    m = len(i)
    symptoms = 0.5 * severity[i] + 0.9 * ill[i] + 0.6 * base[i, 0] + rng.normal(0, 0.4, m)
    glucose = 5.5 + 0.4 * severity[i] + 0.8 * base[i, 1] + rng.normal(0, 0.3, m)
    r = {"site": np.full(m, site), "patient": i, "year": np.full(m, year), "age": age[i],
         "bmi": bmi[i], "symptoms": symptoms.round(2),
         "glucose": (glucose * (18.0 if p["unit"] == "mg/dL" else 1.0)).round(1),
         "heart_rate": (75 + 6 * severity[i] + 4 * ill[i] + rng.normal(0, 8, m)).round(),
         "ill": ill[i]}
    a, b = policy if policy else (p["test_a"], p["test_b"])
    push = 3.0 * flag(r) if flag else 0.0
    r["tested"] = rng.random(m) < _sigmoid(a + b * symptoms + push)
    r["panel"] = r["tested"].astype(float)                    # the panel was ordered
    r["label"] = r["ill"] & r["tested"]
    return r


def matrix(r, features=FEATURES):
    return np.column_stack([r[f] for f in features])


def join(*parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
