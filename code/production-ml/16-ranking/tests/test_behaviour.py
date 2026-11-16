"""What ch. 16 relies on, checked in CI on a small generated shop: candidates are unseen and
best first; DCG and nDCG match a hand computation and lab.rankmetrics; the swap experiment
swaps only the first slot with the drawn one; IPW with every weight capped at 1 is the
unweighted model; the offline ratio is 1 on the logged order; and team-draft pages hold
distinct items, five from each ranker, each in its ranker's order."""
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
SMALL = {"world = make_recsim(seed=0)": "world = make_recsim(seed=5, users=400, items=300)",
         "requests(20_000, seed=1)": "requests(2_000, seed=1)", "requests(5_000, seed=3)": "requests(500, seed=3)",
         "def swap_experiment(n=20_000": "def swap_experiment(n=2_000"}


def before_run(step, stop):
    """The step's definitions and data on a small shop, without its run."""
    src = (HERE / "steps" / f"{step}.py").read_text(encoding="utf8")
    for old, new in SMALL.items():
        src = src.replace(old, new, 1)
    space: dict = {}
    exec(compile(src[:src.index(stop)], step, "exec"), space)
    return space


S = before_run("s12_interleave", "N = 40_000")
V = before_run("s10_ipw_variance", "deep = world.show")


def test_candidates_unseen_and_best_first():
    users, days = S["requests"](50, seed=30)
    cand, x = S["candidates"](users, days)
    assert cand.shape == (50, S["K"]) and x.shape == (50, S["K"], len(S["NAMES"]))
    seen = S["R"][users].toarray() > 0
    assert not np.take_along_axis(seen, cand, axis=1).any()
    assert (np.diff(x[:, :, 0], axis=1) <= 1e-12).all()  # the factorisation score, best first
    assert all(len(set(row)) == S["K"] for row in cand)


def test_dcg_and_ndcg():
    g = np.array([[3.0, 2.0, 0.0, 1.0]])
    assert S["dcg"](g, k=3)[0] == pytest.approx(3 + 2 / np.log2(3))
    gain = S["gain"]
    assert S["ndcg"](gain) == pytest.approx(1.0)
    rnd = S["ndcg"](np.random.default_rng(0).random(gain.shape))
    assert 0 < rnd < 1
    assert S["ndcg"](S["TODAY"]) == pytest.approx(S["ndcg_at_k"](gain, S["PAGE"]).mean())


def test_swap_experiment_relative_to_first():
    propensity, counts = S["swap_experiment"](n=2_000, seed=8)
    assert propensity[0] == 1.0 and counts.sum() == 2_000 and len(propensity) == S["PAGE"]
    assert (propensity[1:] < 1).all()


def test_ipw_capped_at_one_is_unweighted():
    a = S["ipw"](clip=1.0).coef_
    b = S["LogisticRegression"](max_iter=1_000).fit(S["flat"](S["x"][:, :S["PAGE"]]), S["click"].ravel()).coef_
    assert np.allclose(a, b, atol=1e-6)
    w = 1 / S["propensity"]
    assert (w >= 1).all() and w[0] == 1


def test_ips_ratio_on_logged_order():
    ratio = V["ips_ratio"](V["TODAY"][:1].repeat(5, 0))
    assert np.allclose(ratio[:, :V["PAGE"]], 1.0) and (ratio[:, V["PAGE"]:] == 0).all()
    clicks = np.zeros((1, V["K"]), dtype=bool)
    clicks[0, [0, 3, 15]] = True
    assert V["ips_estimate"](clicks, ratio[:1])[0] == pytest.approx(2.0)


def test_team_draft():
    rng = np.random.default_rng(0)
    a, b = np.arange(30), np.arange(30)[::-1].copy()
    for _ in range(20):
        page, team = S["team_draft"](a, b, rng)
        assert len(set(page)) == S["PAGE"] and sum(team) == S["PAGE"] // 2
        for t, ranking in ((0, a), (1, b)):
            mine = [p for p, tm in zip(page, team, strict=True) if tm == t]
            pos = [int(np.where(ranking == p)[0][0]) for p in mine]
            assert pos == sorted(pos)
    same, team = S["team_draft"](a, a, rng)
    assert same == list(range(S["PAGE"]))


def test_sessions_needed():
    diff = np.array([1.0, -1.0, 1.0, 0.0, 1.0])
    assert S["sessions_needed"](diff) == pytest.approx((1.96 + 0.84) ** 2 * diff.var() / diff.mean() ** 2)
