"""What the chapter claims about accumulation, Adam's scale invariance and the clip fraction, on small cases: CI
checks this."""
import ast
import copy
import subprocess
import sys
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
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_the_identity_step_runs_and_asserts():
    out = subprocess.run([sys.executable, str(STEPS / "s01_identity.py")], capture_output=True, text=True,
                         check=True).stdout
    assert "110,016 gradient entries" in out


def test_clip_fraction_counts_updates_above_the_threshold_in_a_window():
    clip_fraction = defs("s07_clip.py", "clip_fraction")["clip_fraction"]
    log = {"before": [0.5, 1.5, 2.0, 0.9, 1.0]}
    assert clip_fraction(log, 1.0) == 0.4 and clip_fraction(log, 1.0, 0, 2) == 0.5 and clip_fraction(log, 1.0, 3) == 0.0


def test_every_batch_of_the_sweep_holds_its_windows_and_the_same_tokens():
    windows = defs("s11_tokens.py", "WINDOWS")["WINDOWS"]
    for b in (4, 8, 16, 32, 64):
        micro, accum = min(b, 16), max(b // 16, 1)
        assert micro * accum == b and (windows // b) * b == windows


def test_adam_on_gradients_times_eight_is_adam_with_eps_over_eight_to_the_last_bit():
    torch.manual_seed(0)
    start = GPT(GPTConfig(32, d=16, heads=2, layers=1, block_size=8))
    x, y = torch.randint(0, 32, (4, 8)), torch.randint(0, 32, (4, 8))

    def train(scale, eps):
        model = copy.deepcopy(start)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, eps=eps)
        for _ in range(5):
            opt.zero_grad()
            (F.cross_entropy(model(x).flatten(0, 1), y.flatten()) * scale).backward()
            opt.step()
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    assert torch.equal(train(8, 1e-8), train(1, 1.25e-9))
    assert not torch.equal(train(8, 1e-8), train(1, 1e-8))
