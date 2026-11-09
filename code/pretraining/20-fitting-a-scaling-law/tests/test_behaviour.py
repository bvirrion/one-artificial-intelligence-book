"""What the chapter's steps claim about objectives, profiles and fixed exponents, on small made-up cases: CI checks
this."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


P = np.repeat([5e4, 1e5, 2e5, 4e5, 9e5], 3)
D = np.tile([2.6e5, 1e6, 4e6], 5)
TRUE = dict(E=1.8, A=480.0, a=0.35, B=2000.0, b=0.37)


def floor(P, D, E=1.8, A=480.0, a=0.35, B=2000.0, b=0.37):
    return E + A * P**-a + B * D**-b


def test_hoffmanns_objective_is_zero_at_the_true_law_and_the_sum_is_the_mean_times_n():
    ns = defs("s03_huber.py", "objective", P=P, D=D, L=floor(P, D))
    x = (math.log(480.0), math.log(2000.0), math.log(1.8), 0.35, 0.37)
    assert ns["objective"](x, np.sum) == pytest.approx(0.0, abs=1e-20)
    wrong = (math.log(480.0), math.log(2000.0), math.log(1.5), 0.35, 0.37)
    assert ns["objective"](wrong, np.sum) == pytest.approx(len(P) * ns["objective"](wrong, np.mean))


def test_the_profile_at_the_true_floor_recovers_the_exponents_and_the_target():
    ns = defs("s06_identify.py", "profile", P=P, D=D, L=floor(P, D), TARGET=(934_656, 2**22))
    rmse, a, b, pred = ns["profile"](1.8)
    assert rmse < 1e-6 and a == pytest.approx(0.35, abs=1e-4) and b == pytest.approx(0.37, abs=1e-4)
    assert pred == pytest.approx(floor(934_656, 2**22), abs=1e-5)
    assert ns["profile"](0.5)[0] > 1e-3  # a wrong floor cannot fit an exact law


def test_fixed_exponents_reduce_the_floor_form_to_linear_least_squares():
    ns = defs("s08_compare.py", "fixed", "loo_fixed")
    rows = [{"parameters": p, "tokens_seen": d, "held_out": floor(p, d, a=0.3478, b=0.3658)} for p, d in zip(P, D,
                                                                                                    strict=True)]
    predict, rmse = ns["fixed"](rows)
    assert rmse < 1e-9 and predict(3e6, 4e7) == pytest.approx(floor(3e6, 4e7, a=0.3478, b=0.3658))
    assert ns["loo_fixed"](rows) < 1e-9
