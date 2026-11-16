"""What ch. 9 relies on, checked in CI: the exact anchor step is stable where an explicit
one is not; the Fisher diagonal of the logistic model; a calendar run trains the right
number of models; the trailing week's block rate; an online model with no step does not
move; and the planted move puts every fraud on the app by day 363."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import continual as C  # noqa: E402


def test_exact_anchor_step_is_stable():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(512, 3))
    y = (rng.random(512) < 0.1).astype(float)
    star = np.array([0.5, -0.5, 1.0])
    w = C.sgd(np.zeros(3), Z, y, lr=1.0, decay=0.0, rng=rng, anchor=(star, np.full(3, 9.2)))
    assert np.abs(w - star).max() < 0.2
    explicit = 1 - 1.0 * 9.2
    assert abs(explicit) > 1 and 1 / (1 + 1.0 * 9.2) < 0.1


def test_fisher_is_mean_of_p_one_minus_p_x_squared():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(200, 4))
    w = rng.normal(size=4)
    p = 1 / (1 + np.exp(-Z @ w))
    expect = np.array([np.mean(p * (1 - p) * Z[:, j] ** 2) for j in range(4)])
    assert np.allclose(C.fisher(w, Z), expect)


def test_calendar_run_counts_models(monkeypatch):
    calls = []
    monkeypatch.setattr(C, "fit", lambda o, X, day, r, **kw: calls.append(r) or (lambda rows: rows[rows]))
    day = np.repeat(np.arange(300, 420), 2)
    for every, n in ((None, 1), (90, 2), (30, 4), (7, 18), (1, 120)):
        calls.clear()
        _, fits = C.run(np.zeros(len(day)), None, day, every)
        assert fits == n == len(calls) and calls[0] == 300


def test_trailing_week_rate():
    blocked = {d: d % 2 for d in range(10)}
    orders = {d: 10 for d in range(10)}
    assert C.rate(blocked, orders, 9) == (1 + 0 + 1 + 0 + 1 + 0 + 1) / 70


def test_online_with_no_step_keeps_its_weights():
    rng = np.random.default_rng(2)
    day = np.repeat(np.arange(730), 4)
    fraud = (rng.random(len(day)) < 0.2).astype(int)
    o = pd.DataFrame({"is_fraud": fraud, "chargeback": fraud, "label_day": day + 20,
                      "amount": rng.uniform(10, 200, len(day))})
    Z = np.column_stack([np.ones(len(day)), rng.normal(size=len(day)) + fraud])
    _, _, hist = C.online(o, day, Z, lr=0.0)
    assert np.allclose(hist[120], hist[729])
    _, _, moved = C.online(o, day, Z, lr=1.0)
    assert not np.allclose(moved[120], moved[729])


def test_the_move_is_complete_by_day_363():
    o, X, day = C.shop.__wrapped__(migrate=2.0, seed=3)
    fraud = (o.is_fraud == 1).to_numpy()
    app = (o.device == "app").to_numpy()
    assert app[fraud & (day >= 363)].all()
    assert app[fraud & (day < 180)].mean() < 0.6
