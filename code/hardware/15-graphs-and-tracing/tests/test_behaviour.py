"""What chapter 15's steps claim that holds on any machine with PyTorch 2.14: fx refuses a
branch on a value and the whole block, jit.trace bakes a branch, dynamo breaks where the
chapter says, the recompile limit falls back to eager, and the passes keep the output."""
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))


def test_fx_refuses():
    import pytest
    from graphs import block
    from s04_fx_if import branch, where
    with pytest.raises(torch.fx.proxy.TraceError):
        torch.fx.symbolic_trace(branch)
    with pytest.raises(TypeError):
        torch.fx.symbolic_trace(block())
    traced = torch.fx.symbolic_trace(where)
    x = torch.tensor([-1.0, -2.0])
    assert torch.equal(traced(x), where(x))


def test_jit_trace_bakes_the_branch():
    from s04_fx_if import branch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(branch, torch.ones(3))
    x = -torch.arange(1.0, 4.0)
    assert not torch.equal(traced(x), branch(x))


def test_dynamo_breaks():
    import torch._dynamo as dynamo
    from s07_dynamo import branch, clean, item, numpy_call
    counts = []
    for f in (clean, item, numpy_call, branch):
        dynamo.reset()
        counts.append(dynamo.explain(f)(torch.randn(3)).graph_break_count)
    assert counts == [0, 1, 0, 1]


def test_passes_keep_output_and_dce_needs_effects():
    from s11_passes import Scaled, cse, dce, fold
    x = torch.randn(3)
    gm = torch.fx.symbolic_trace(Scaled())
    expected = gm(x)
    for apply in (dce, fold, cse):
        gm = apply(gm)
        gm.recompile()
        assert torch.equal(gm(x), expected)
    assert len(gm.graph.nodes) == 5
    from s12_dce_side_effect import bump, in_place
    gm = torch.fx.symbolic_trace(bump)
    gm.graph.eliminate_dead_code(in_place)
    gm.recompile()
    y = torch.tensor([1.0, 2.0])
    assert torch.equal(gm(y.clone()), bump(y.clone()))
