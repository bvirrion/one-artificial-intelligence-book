"""What ch. 22 relies on, checked in CI on a small generated shop: the daily looks of
s06 against direct means, the sequential p-value only falls and stays valid on A/A
looks, the guardrail verdict of s11 on planted effects, and the exercises' trick of
picking each user's outcome from two runs."""
import ast
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from lab import expsim
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


SMALL = expsim.make_traffic(seed=3, users=6_000)


def space(**extra):
    return {"np": np, "sp": sp, "stats": stats, "expsim": expsim, "traffic": SMALL,
            "DAYS": SMALL.days, **extra}


def test_looks_match_direct_means():
    daily = expsim.per_user(expsim.run(SMALL), SMALL.n, days=SMALL.days)["converted"]
    f = functions("s06_peeking", {"looks"}, space(daily=daily))
    arm = expsim.assign(SMALL.user, "t")
    diff, se, n, v = f["looks"](arm, daily)
    for d in (0, 6, 13):
        seen = SMALL.arrival <= d
        y = daily[:, d]
        a, b = y[seen & (arm == 0)], y[seen & (arm == 1)]
        assert np.isclose(diff[d], b.mean() - a.mean())
        assert np.isclose(se[d], np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        assert n[d] == min(len(a), len(b))
        assert np.isclose(v[d], a.var(ddof=1) + b.var(ddof=1))


def test_sequential_p_only_falls():
    f = functions("s07_sequential", {"p_sequential", "p_naive"}, space(TAU=0.01))
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 0.01, 14)
    n = np.arange(1, 15) * 1_000.0
    p = f["p_sequential"](diff, None, n, np.full(14, 0.25))
    assert (np.diff(p) <= 0).all() and (p <= 1).all()
    assert np.isclose(f["p_naive"](1.96, 1.0), 0.05, atol=1e-3)


def test_verdict_on_planted_effects():
    arm = expsim.assign(SMALL.user, "checkout-v2")
    f = functions("s11_guardrails", {"verdict"},
                  {"expsim": expsim, "arm": arm, "ALLOWED": {"latency": 50.0,
                                                            "refunds": 0.10}})
    slow = expsim.Effect(conversion=0.8, latency_ms=300)
    out = f["verdict"](expsim.per_user(expsim.run(SMALL, arm, slow), SMALL.n))
    assert out.startswith("DO NOT SHIP: latency")  # the OEC wins; refunds may be unresolved
    inert = f["verdict"](expsim.per_user(expsim.run(SMALL, arm), SMALL.n))
    assert inert.startswith("DO NOT SHIP: no win")


def test_picking_outcomes_equals_running_the_arms():
    import abkit  # the 100,000-user shop of the exercises; one run per arm is cheap
    effect = expsim.Effect(conversion=0.05)
    both = abkit.outcomes(effect)
    arm = expsim.assign(abkit.traffic.user, "pick")
    direct = expsim.per_user(expsim.run(abkit.traffic, arm, effect), abkit.N)
    for key in ("orders", "revenue", "refunds", "converted"):
        assert np.array_equal(abkit.pick(both, arm, key), direct[key])
