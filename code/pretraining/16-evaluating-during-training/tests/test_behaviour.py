"""What the chapter claims about its window losses, its bracket count and its rank correlation, on small cases: CI
checks this."""
import ast
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_window_losses_are_one_number_per_window_whose_mean_is_the_plain_loss():
    config = GPTConfig(16, d=8, heads=2, layers=1, block_size=4)
    torch.manual_seed(0)
    data = torch.randint(16, (4 * 5 + 1,))
    ns = defs("s01_cost.py", "window_losses", G3=config, VAL=data)
    model = GPT(config).eval()
    losses = ns["window_losses"](model)
    assert losses.shape == (5,)
    x, y = data[:-1].view(5, 4), data[1:].view(5, 4)
    with torch.no_grad():
        plain = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    assert torch.allclose(losses.mean(), plain, atol=1e-6)


def test_a_closing_bracket_counts_when_no_open_bracket_of_its_kind_is_waiting():
    unmatched = defs("s04_signals.py", "unmatched", VAL=torch.zeros(8 * 4096 + 16, dtype=torch.long))["unmatched"]
    assert unmatched("f(a[b]{c})") == 0
    assert unmatched(")(") == 1
    assert unmatched("(]") == 1
    assert unmatched("}} and )") == 3
    assert unmatched("((") == 0  # an open bracket left open is not counted


def test_the_rank_correlation_is_one_for_any_increasing_map_and_minus_one_reversed():
    ns = defs("s05_rank.py", "rank_correlation", VAL=torch.zeros(8 * 4096 + 16, dtype=torch.long))
    a = np.array([3.9, 3.7, 3.6, 3.4, 3.1])
    assert abs(ns["rank_correlation"](a, np.exp(a)) - 1) < 1e-12
    assert abs(ns["rank_correlation"](a, -a) + 1) < 1e-12
