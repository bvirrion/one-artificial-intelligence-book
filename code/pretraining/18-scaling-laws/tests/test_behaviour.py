"""What the chapter's steps claim about their fits and counts, on small made-up cases: CI checks this."""
import ast
import warnings
from pathlib import Path

import numpy as np
import pytest
from lab.accounting import flops
from lab.gpt import GPTConfig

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


def test_the_straight_line_recovers_a_power_law_and_its_r2_is_one():
    line = defs("s03_loglog.py", "line")["line"]
    x = np.array([2.0**18, 2.0**20, 2.0**22])
    s, c, r2 = line(x, 7.0 * x**-0.1)
    assert s == pytest.approx(-0.1) and np.exp(c) == pytest.approx(7.0) and r2 == pytest.approx(1.0)


def test_by_keys_each_run_by_size_and_tokens():
    by = defs("s02_tokens.py", "by")["by"]
    rows = [{"name": "G1", "tokens_seen": 5, "held_out": 3.0}, {"name": "G3", "tokens_seen": 5, "held_out": 2.0}]
    assert by(rows, "name", "tokens_seen") == {("G1", 5): 3.0, ("G3", 5): 2.0}


def test_the_raw_residuals_are_zero_at_the_law_and_nan_where_the_predicted_loss_is_negative():
    P, D = np.array([1e5, 1e6]), np.array([1e6, 1e7])
    L = 1.5 + 400 * P**-0.3 + 300 * D**-0.3
    residuals = defs("s07_unbounded.py", "residuals", P=P, D=D, L=L)["residuals"]
    assert np.allclose(residuals((1.5, 400, 0.3, 300, 0.3)), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(residuals((-100.0, 400, 0.3, 300, 0.3))).all()


def test_training_flops_are_three_forward_passes_per_update():
    count = defs("s13_cost.py", "training_flops")["training_flops"]
    row = {"config": {"d": 64, "heads": 4, "blocks": 2, "block_size": 64, "batch": 16, "steps": 10}}
    assert count(row) == 3 * flops(GPTConfig(528, 64, 4, 2, 64), 64, 16)["total"] * 10
