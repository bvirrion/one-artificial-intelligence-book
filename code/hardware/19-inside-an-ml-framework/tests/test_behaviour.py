"""What chapter 19's helpers claim, on small cases: the call-loop sizes, the FLOP counter
against PyTorch's on a linear layer, and our dispatcher's path and gradients."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s11_tiny_dispatch as tiny  # noqa: E402
from calls import loops  # noqa: E402
from s05_flop_counter import CountFlops  # noqa: E402


def test_loops():
    assert loops(1) == 1000 and loops(10**4) == 100 and loops(10**7) == 1


def test_flop_counter():
    layer, x = torch.nn.Linear(16, 8), torch.ones(4, 16, requires_grad=True)
    with CountFlops() as ours:
        layer(x).sum().backward()
    with FlopCounterMode(display=False) as theirs:
        layer(x).sum().backward()
    assert sum(ours.flops.values()) == theirs.get_total_flops() == 3 * 2 * 4 * 16 * 8


def test_tiny_dispatch():
    tiny.TRACE.clear()
    w, x = tiny.tensor(np.array([1.0, 2.0]), requires_grad=True), tiny.tensor(np.ones(2))
    z = tiny.dispatch("mul", w, x)
    assert tiny.TRACE == ["mul:Autograd", "mul:CPU"] and not tiny.EXCLUDED
    z.sum().backward()
    assert np.array_equal(w.grad, x.data)
    tiny.TRACE.clear()
    tiny.dispatch("add", x, x)
    assert tiny.TRACE == ["add:CPU"]                     # no tensor requires a gradient
