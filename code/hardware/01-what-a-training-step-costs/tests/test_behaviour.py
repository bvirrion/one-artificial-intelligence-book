"""What chapter 1's steps claim where it does not depend on the machine's speed: the classes of FLOPs add up to
lab.accounting's total, the classes of time cover the arithmetic operators of a real step, the hooks see every
module once a forward, and lab.timing's interleaving and profile are used as the chapter says."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch
from lab.accounting import flops
from lab.base_model import BASE, SMALL, TINY

STEPS = Path(__file__).resolve().parents[1] / "steps"
EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


@pytest.fixture(scope="module")
def s07():
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / "s07_rates.py"), run_name="test")


@pytest.mark.parametrize("cfg,B,T", [(TINY, 8, 16), (SMALL, 16, 64), (BASE, 8, 128)])
def test_class_flops_partition_lab_accounting(s07, cfg, B, T):
    counts = s07["class_flops"](cfg, B, T)
    forward = flops(cfg, T, B)["total"]
    assert sum(counts.values()) - counts["loss"] - counts["clip and AdamW"] == 3 * forward
    assert counts["matrix products"] / sum(counts.values()) > 0.85


def test_every_arithmetic_operator_has_a_class(s07):
    """The eighth class holds no operator that computes: views, transposes, autograd nodes and wrappers only."""
    from lab.timing import profile_table
    rows = profile_table(s07["gradients"], steps=1, warmup=1)
    other = {r["name"] for r in rows if s07["classify"](r["name"]) == "views, autograd, dispatch"}
    computing = {"aten::mm", "aten::addmm", "aten::bmm", "aten::gelu", "aten::_softmax", "aten::copy_",
                 "aten::native_layer_norm", "aten::_log_softmax", "aten::add", "aten::mul"}
    assert not other & computing
    assert all(s07["classify"](n) != "views, autograd, dispatch" for n in computing)


def test_hooks_time_each_module_once_a_forward():
    with redirect_stdout(io.StringIO()) as out:
        st = runpy.run_path(str(STEPS / "s08_modules.py"), run_name="test")
    assert all(len(v) == 35 for v in st["spent"].values()) and len(st["spent"]) == 5
    assert "whole forward" in out.getvalue()


def test_slow_gelu_keeps_the_result():
    import sys
    sys.path.insert(0, str(EXERCISES))
    try:
        from ex7_attribution_check import SlowGELU
    finally:
        sys.path.pop(0)
    u = torch.randn(4, 8)
    assert torch.equal(SlowGELU()(u), torch.nn.functional.gelu(u))
