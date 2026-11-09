"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import contextlib
import io
import random
from pathlib import Path

import numpy as np
import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(name, cut=None):
    source = (STEPS / name).read_text(encoding="utf8")
    if cut:
        source = source.split(cut)[0]
    ns = {"__name__": "under_test"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, name, "exec"), ns)
    return ns


SCALAR = load("s11_scalar_cost.py", cut="def matmul_scalars")
TENSOR = load("s19_property_shapes.py", cut="worst, skipped = compare(500)")
Value, backward = SCALAR["Value"], SCALAR["backward"]
Tensor = TENSOR["Tensor"]


def test_a_node_used_twice_adds():
    x = Value(3.0)
    u = x * x
    backward(u + u * u)
    assert x.grad == 114.0


def test_mutant_preorder_walk_gets_the_wrong_answer():
    ns = load("s04_topological.py")
    x, y = ns["build"]()
    y.grad = 1.0
    for node in ns["depth_first_preorder"](y):
        if node.vjp is not None:
            for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                parent.grad = parent.grad + part
    assert x.grad != 114.0 and x.grad == 6.0


def test_scalar_ops_against_torch():
    a, b = Value(0.7), Value(1.3)
    backward((a * b + a / b).tanh() * (a * a + 1.0).log() * (b - 0.5 * a).exp())
    ta, tb = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (0.7, 1.3))
    out = (ta * tb + ta / tb).tanh() * (ta * ta + 1.0).log() * (tb - 0.5 * ta).exp()
    out.backward()
    assert a.grad == pytest.approx(ta.grad.item(), abs=1e-12) and b.grad == pytest.approx(tb.grad.item(), abs=1e-12)


def test_iterative_sort_takes_a_deep_graph():
    x = Value(1.0)
    y = x
    for _ in range(3000):
        y = y + x
    backward(y)
    assert x.grad == 3001.0


def test_mutant_recursive_sort_does_not():
    ns = load("s10_recursion.py", cut="x = Value(1.0)")
    x = ns["Value"](1.0)
    y = x
    for _ in range(3000):
        y = y + x
    with pytest.raises(RecursionError):
        ns["backward"](y)


def test_property_shapes_small():
    worst, _ = TENSOR["compare"](60)
    assert worst < 1e-6


def test_mutant_transposed_matmul_is_caught_on_rectangles():
    good = Tensor.__matmul__

    def bad(self, other):
        a, b = self.data, other.data
        return Tensor(a @ b, (self, other), lambda g: (g @ b, a.T @ g), "@")

    Tensor.__matmul__ = bad
    try:
        with pytest.raises(ValueError):
            TENSOR["compare"](200)
    finally:
        Tensor.__matmul__ = good


def test_mutant_no_unbroadcast_is_caught():
    keep = TENSOR["unbroadcast"]
    TENSOR["unbroadcast"] = lambda g, shape: g
    try:
        with pytest.raises((AssertionError, ValueError)):
            TENSOR["compare"](60)
    finally:
        TENSOR["unbroadcast"] = keep


def test_mutant_shape_only_test_misses_the_wrong_transpose():
    rng = np.random.default_rng(0)
    sym = rng.normal(size=(3, 3))
    sym = sym + sym.T
    assert np.allclose(np.ones((3, 3)) @ sym, np.ones((3, 3)) @ sym.T)
    gen = rng.normal(size=(3, 3))
    assert not np.allclose(np.ones((3, 3)) @ gen, np.ones((3, 3)) @ gen.T)


def test_unbroadcast_keeps_the_parent_shape():
    un = TENSOR["unbroadcast"]
    assert un(np.ones((2, 4, 3)), (2, 1, 3)).shape == (2, 1, 3)
    assert un(np.ones((2, 4, 3)), (4, 1)).shape == (4, 1)
    assert un(np.ones(5), ()).shape == ()
    assert un(np.ones(5), ()).item() == 5.0


def test_xent_stable_where_the_built_up_one_fails():
    ns = load("s17_xent.py", cut="y = np.array([0, 1])")
    y = np.array([0, 1])
    z = np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    a, b = ns["Tensor"](z), ns["Tensor"](z)
    ns["backward"](ns["xent_from_ops"](a, y))
    ns["backward"](ns["xent_stable"](b, y))
    assert np.allclose(a.grad, b.grad)
    with np.errstate(all="ignore"):
        big = ns["xent_from_ops"](ns["Tensor"](z * 800), y)
        assert np.isnan(big.data)
    assert np.isfinite(ns["xent_stable"](ns["Tensor"](z * 800), y).data)


def test_dual_numbers_agree_with_reverse():
    ns = load("s20_forward_mode.py", cut="print(")
    Dual = ns["Dual"]
    random.seed(0)
    for _ in range(20):
        a0, b0 = random.uniform(-1, 1), random.uniform(0.5, 2)
        fa = ns["f"](Dual(a0, 1.0), Dual(b0)).tangent
        t = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
        ((t * b0 + t).tanh() * b0).backward()
        assert fa == pytest.approx(t.grad.item(), abs=1e-12)
