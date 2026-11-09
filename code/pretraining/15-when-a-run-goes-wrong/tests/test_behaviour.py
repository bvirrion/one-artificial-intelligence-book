"""What the chapter claims about its faults, its masked loss, its hooks and its update ratio, on small cases: CI checks
this."""
import ast
from pathlib import Path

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


def test_the_masked_loss_is_the_plain_loss_without_padding_and_nan_on_an_empty_window():
    ns = defs("s05_nan_where.py", "window_mean_loss", PAD=9)
    logits, y = torch.randn(3, 4, 10), torch.randint(9, (3, 4))
    plain = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    assert torch.allclose(ns["window_mean_loss"](logits, y), plain)
    y[1, 2:] = 9  # a short window counts its own tokens only
    short = F.cross_entropy(logits[1, :2], y[1, :2])
    assert torch.allclose(ns["window_mean_loss"](logits[1:2], y[1:2]), short)
    y[2] = 9  # an empty window: 0 / 0
    assert torch.isnan(ns["window_mean_loss"](logits, y))


def test_the_update_ratio_is_the_update_over_the_weights():
    ns = defs("s01_harness.py", "ratio")
    w = torch.nn.Parameter(torch.full((4,), 2.0))
    before = [w.detach().clone()]
    with torch.no_grad():
        w += 0.5
    assert abs(ns["ratio"]([w], before) - 0.25) < 1e-7


def test_forward_hooks_name_the_first_module_whose_output_is_not_finite():
    ns = defs("s05_nan_where.py", "FirstNonFinite", corrupt_shard=lambda step, x, y: (x, y))
    model = GPT(GPTConfig(16, d=8, heads=2, layers=1, block_size=4))
    watch = ns["FirstNonFinite"]()
    watch.setup(model)
    x = torch.randint(16, (2, 4))
    watch.batch(6, x, x)
    model(x)
    assert watch.found is None
    with torch.no_grad():
        model.token.weight[3] = float("nan")
    watch.batch(7, x, x)
    model(torch.full((2, 4), 3))
    assert watch.found == (8, "token")


def test_the_stuck_loader_serves_the_batch_of_update_300_for_ever():
    ns = defs("s13_watch.py", "one", "stuck")
    batches = [(torch.full((2, 3), s), torch.full((2, 3), s)) for s in range(299, 303)]
    out = [ns["one"](s, *b) for s, b in zip(range(299, 303), batches, strict=True)]
    assert out[0][0][0, 0] == 299 and all(o[0][0, 0] == 300 for o in out[1:])
