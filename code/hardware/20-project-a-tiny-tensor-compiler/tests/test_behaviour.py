"""What chapter 20's compiler claims, on small cases checked by hand: broadcasting, offsets,
fusion groups, lowering, and compiled code equal to the interpreter."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from tinycomp_c import HEADER_EXP, CompileError, compile_graph, counted, kernels_of  # noqa: E402
from tinycomp_fuse import fuse  # noqa: E402
from tinycomp_graph import Graph, ShapeError, broadcast  # noqa: E402
from tinycomp_interp import interpret  # noqa: E402
from tinycomp_loops import index  # noqa: E402

needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def test_broadcast_and_index():
    assert broadcast((4, 1), (1, 8)) == (4, 8) and broadcast((8,), (4, 8)) == (4, 8)
    with pytest.raises(ShapeError):
        broadcast((4, 8), (4,))
    assert index((8,), (4, 8), ("i", "j")) == "j"
    assert index((4, 1), (4, 8), ("i", "j")) == "i"
    assert index((4, 8), (4, 8), ("i", "j")) == "i*8 + j"
    assert index((), (4, 8), ("i", "j")) == "0"


def test_fusion_groups():
    g = Graph()
    x = g.input("x", (3, 4))
    t = g.exp(x * 2.0)
    g.sum(g.gelu(t) + t)
    groups = fuse(g)
    assert [[n.op for n in group] for group in groups] == [["mul", "exp"], ["gelu", "add", "sum"]]
    h = Graph()
    a, w = h.input("a", (3, 5)), h.input("w", (5, 4))
    h.gelu(h.matmul(a, w) + h.input("b", (4,)))
    assert [[n.op for n in group] for group in fuse(h)] == [["matmul", "add", "gelu"]]
    allocated, moved = counted(h, kernels_of(h))
    assert allocated == 8 * 12 and moved == 8 * (15 + 20 + 4 + 12)


@needs_gxx
def test_compiled_equals_interpreter():
    g = Graph()
    x, col = g.input("x", (3, 4)), g.input("col", (3, 1))
    g.sum(g.gelu(x * col + 1.0))
    rng = np.random.default_rng(0)
    inputs = {"x": rng.standard_normal((3, 4)), "col": rng.standard_normal((3, 1))}
    ref = interpret(g, inputs)[0]
    for header in (None, HEADER_EXP):
        out = (compile_graph(g) if header is None else compile_graph(g, header=header))(inputs)
        assert np.allclose(out, ref, rtol=1e-13, atol=1e-13)
    bad = Graph()
    bad.exp(bad.input("exp", (2,)))
    with pytest.raises(CompileError):
        compile_graph(bad, cname=lambda name: name)
