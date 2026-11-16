"""What ch. 4 relies on, checked in CI: recent labels are missing, the schema catches four of the five planted faults
and passes the duplicated export, and confident learning finds random flips on a small synthetic task."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lab.shopworld import FAULTS, inject, make_world

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import labels  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return make_world(seed=0, days=90)


def test_recent_labels_are_missing(world):
    o = world.orders
    known = world.labels_known_at(90)
    last = o.day >= 83
    assert known[last].mean() < 0.25 * o.is_fraud[last].mean()
    assert known.sum() <= o.chargeback.sum()
    assert (o.label_day[o.chargeback == 1] - o.day[o.chargeback == 1]).max() <= 61


def test_schema_catches_column_faults(world):
    o = world.orders
    schema = labels.infer_schema(o[o.day < 60])
    clean = labels.validate(o[o.day == 70], schema)
    extra = {}
    for fault in FAULTS:
        day = inject(o, fault, 70)
        extra[fault] = bool(set(labels.validate(day[day.day == 70], schema)) - set(clean))
    assert extra == {"cents": True, "dropped_join": True, "null_feature": True, "renamed_category": True,
                     "duplicates": False}
    assert inject(o, "duplicates", 70).order_id.duplicated().any()


def test_confident_learning_finds_random_flips():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (X.a + 0.5 * X.b + rng.normal(scale=0.3, size=n) > 1.0).astype(int).to_numpy()
    flip = rng.random(n) < 0.05
    noisy = np.where(flip, 1 - y, y)
    flag = labels.confident_flags(labels.out_of_fold(X, noisy), noisy)
    assert flag[flip].mean() > 0.6 and flip[flag].mean() > 0.5  # base rate 0.05
