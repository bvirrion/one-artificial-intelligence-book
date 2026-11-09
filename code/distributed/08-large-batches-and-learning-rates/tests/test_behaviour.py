"""What the chapter claims, on small runs: this is what CI checks. No test here reads a timing or opens a socket."""
import ast
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]


def load(step, **override):
    """A step's definitions and the code before its last definition; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def counting(space):
    """Wrap the step's batch maker so that it records the size of every batch it hands out."""
    seen, make = [], space["global_batch"]

    def wrapped(*args):
        x, y = make(*args)
        seen.append(x.shape[0])
        return x, y

    space["global_batch"] = wrapped
    return seen


def test_the_budget_is_counted_in_examples():
    space = load("s02_budget.py")
    seen = counting(space)
    for batch in (32, 128, 512):
        seen.clear()
        space["train"](batch, 0.25, examples=1_024)
        assert sum(seen) == 1_024 and set(seen) == {batch}


def test_a_budget_in_steps_fails_the_same_check():
    """The mutant: the same loop with the budget counted in steps gives the larger batch more examples."""
    space = load("s02_budget.py")
    seen = counting(space)
    totals = []
    for batch in (32, 128):
        seen.clear()
        space["train"](batch, 0.25, examples=8 * batch)  # 8 steps each, as a per-step benchmark would run them
        totals.append(sum(seen))
    assert totals[0] != totals[1]


def test_a_rate_past_the_limit_diverges_and_one_below_trains():
    space = load("s09_diverge.py")
    trace, n = [], 128 * 20
    assert space["train"](128, 2.0, examples=n, trace=trace) == space["train"](128, 2.0, examples=n) and trace[-1] < trace[0]
    diverged = space["train"](128, 16.0, examples=n)
    assert diverged != diverged  # nan


def test_power_iteration_finds_the_top_eigenvalue_of_a_known_matrix():
    """sharpness() on a quadratic loss 1/2 w^T A w, whose Hessian is A, returns the largest eigenvalue of A."""
    space = load("s10_curvature.py")
    a = torch.diag(torch.tensor([3.0, 1.0, 0.5, 0.1]))

    class Quadratic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))

        def forward(self, x):
            return x

    model = Quadratic()
    space["F"] = type("F", (), {"cross_entropy": staticmethod(lambda *_: 0.5 * model.w @ a @ model.w)})
    assert abs(space["sharpness"](model, iters=60) - 3.0) < 1e-4
    assert abs(space["limit"](3.0) - 2 * 1.9 / 3) < 1e-12


def test_summing_over_four_ranks_is_the_linear_rule_bit_for_bit():
    space = load("s12_sum.py")
    assert space["train"](128, 0.25, examples=640, scale=4) == space["train"](128, 1.0, examples=640)
