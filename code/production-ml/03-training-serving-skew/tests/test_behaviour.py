"""What ch. 3 relies on, checked in CI: the server's clock shifts the served hour, a served 0 differs from a missing
gap on exactly the first orders, the shared definitions agree on every row under any clock, and the parity check
catches the first service on UTC but not its hour on the shop's clock."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from lab.shopworld import make_world

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import skew  # noqa: E402


@pytest.fixture(scope="module")
def orders():
    return make_world(seed=0, days=40).orders


@pytest.fixture(autouse=True)
def restore_clock():
    before = os.environ.get("TZ")
    yield
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


def test_utc_server_shifts_hour_by_five(orders):
    skew.set_clock("UTC")
    X, S = skew.batch_features(orders), skew.serve(orders)
    assert ((S.hour_local - X.hour_local) % 24 == 5).all()
    skew.set_clock("Etc/GMT+5")
    assert (skew.serve(orders).hour_local == X.hour_local).all()


def test_default_zero_only_on_first_orders(orders):
    X, S = skew.batch_features(orders), skew.serve(orders)
    first = X.hours_since_card_prev.isna()
    assert (S.hours_since_card_prev[first] == 0).all()
    assert (S.hours_since_card_prev[~first] - X.hours_since_card_prev[~first]).abs().max() < 1e-9


def test_single_definition_agrees_under_any_clock(orders):
    X = skew.batch_features(orders)
    for tz in ("UTC", "Asia/Tokyo"):
        skew.set_clock(tz)
        S = skew.serve(orders, skew.online_single)
        same = (X == S) | (X.isna() & S.isna())
        assert same.all().all()


def test_parity_steps_pass_and_catch_the_mutant():
    run = [sys.executable, str(HERE / "steps/s11_parity_test.py")]
    out = subprocess.run(run, capture_output=True, text=True, check=True, cwd=HERE).stdout
    assert out.count(": 0 failures") == 3
    out = subprocess.run([sys.executable, str(HERE / "steps/s12_mutant.py")], capture_output=True, text=True,
                         check=True, cwd=HERE).stdout
    lines = dict(line.split(":", 1) for line in out.strip().splitlines())
    assert "hour_local" in lines["TZ=UTC       "] and "hour_local" not in lines["TZ=Etc/GMT+5 "]
