"""The generator and the evaluation helpers, without a trained model: reproducible records,
labels that need a test, the unit shortcut, patients kept whole by the split, and the
interval's behaviour."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import records  # noqa: E402


def test_records_are_reproducible_and_complete():
    a, b = records.records("B", 200, seed=3), records.records("B", 200, seed=3)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert set(records.FEATURES) <= set(a) and len({len(v) for v in a.values()}) == 1


def test_label_needs_a_test_and_the_panel_records_it():
    r = records.records("C", 500, seed=0)
    assert not (r["label"] & ~r["tested"]).any()
    assert np.array_equal(r["label"], r["ill"] & r["tested"])
    assert np.array_equal(r["panel"] == 1.0, r["tested"])


def test_patients_are_the_same_every_year():
    one, two = records.records("A", 300, seed=1), records.records("A", 300, seed=1, year=2)
    first = {p: (a, i) for p, a, i in zip(one["patient"], one["age"], one["ill"], strict=True)}
    assert all(first[p] == (a, i) for p, a, i in zip(two["patient"], two["age"], two["ill"],
                                                    strict=True) if p in first)


def test_glucose_unit_follows_the_site():
    for site, p in records.SITES.items():
        g = np.median(records.records(site, 300, seed=0)["glucose"])
        assert (g > 50) == (p["unit"] == "mg/dL")


def test_a_policy_override_changes_testing():
    usual = records.records("A", 1000, seed=0)["tested"].mean()
    fewer = records.records("A", 1000, seed=0, policy=(-1.5, 1.5))["tested"].mean()
    assert fewer < usual - 0.3


def test_flag_raises_testing_of_flagged_visits():
    r = records.records("B", 1000, seed=0, year=2, flag=lambda r: r["age"] > 60)
    old = r["age"] > 60
    assert r["tested"][old].mean() > r["tested"][~old].mean() + 0.3


def test_split_by_patient_keeps_patients_whole():
    r = records.join(records.records("A", 300, seed=0), records.records("B", 300, seed=0))
    train = evaluate.by_patient(r)
    key = np.char.add(r["site"], r["patient"].astype(str))
    assert not set(key[train]) & set(key[~train])
    assert 0.75 < train.mean() < 0.85


def test_auc_interval_contains_the_estimate_and_is_exact_for_a_perfect_score():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.3
    p = y + rng.normal(0, 0.8, 400)
    auc, low, high = evaluate.auc_ci(y, p, np.arange(400), n=100)
    assert low < auc < high and high - low < 0.15
    assert evaluate.auc_ci(y, y.astype(float), np.arange(400), n=20) == (1.0, 1.0, 1.0)
