"""What ch. 1 relies on, checked in CI: a random split of bursty orders scores above a time split, a balanced-sample
threshold over-blocks at the real base rate, recent labels are missing, and checkout's payload crashes the model."""
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

STEPS = Path(__file__).resolve().parents[1] / "steps"
PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, n_jobs=1, deterministic=True,
              force_col_wise=True, verbose=-1, random_state=0)


@pytest.fixture(scope="module")
def world():
    return make_world(seed=0)


def test_random_rows_leak_through_bursts(world):
    o = world.orders
    X, y = features(o), o.is_fraud.values
    late = (o.day >= 270).values
    rows = np.random.default_rng(0).random(len(o)) >= 0.8
    rand = lgb.LGBMClassifier(**PARAMS).fit(X[~rows], y[~rows])
    timed = lgb.LGBMClassifier(**PARAMS).fit(X[(o.day < 240).values], y[(o.day < 240).values])
    s = rows & late
    a_rand = roc_auc_score(y[s], rand.predict_proba(X[s])[:, 1])
    a_time = roc_auc_score(y[late], timed.predict_proba(X[late])[:, 1])
    assert a_rand > a_time + 0.01
    seen = o.card_id[s & (y == 1)].isin(o.card_id[~rows])
    assert seen.mean() > 0.7


def test_balanced_threshold_overblocks(world):
    o = world.orders
    X, y = features(o), o.is_fraud.values
    early = np.flatnonzero((o.day < 240).values)
    fraud, good = early[y[early] == 1], early[y[early] == 0]
    keep = np.concatenate([fraud, np.random.default_rng(0).choice(good, len(fraud), replace=False)])
    model = lgb.LGBMClassifier(**PARAMS).fit(X.iloc[keep], y[keep])
    test = (o.day >= 270).values
    block = model.predict_proba(X[test])[:, 1] >= 0.5
    assert block.mean() > 4 * y[test].mean() and y[test][block].mean() < 0.2


def test_recent_labels_are_missing(world):
    o = world.orders
    known = world.labels_known_at(270)
    old, recent = (o.day < 180) & (o.is_fraud == 1), (o.day >= 263) & (o.day < 270) & (o.is_fraud == 1)
    assert known[old].mean() > 0.85 and known[recent].mean() < 0.1


def test_checkout_payload_crashes_and_system_has_eight_parts():
    out = subprocess.run([sys.executable, str(STEPS / "s09_contract.py")], capture_output=True, text=True)
    assert out.returncode != 0 and "KeyError" in out.stderr and "card_age_days" in out.stdout
    parts = subprocess.run([sys.executable, str(STEPS / "s11_system.py")], capture_output=True, text=True,
                           check=True).stdout
    assert "8 parts" in parts and all(f"ch. {n}" in parts or f", {n}" in parts for n in (1, 2, 5, 6, 7, 9))
