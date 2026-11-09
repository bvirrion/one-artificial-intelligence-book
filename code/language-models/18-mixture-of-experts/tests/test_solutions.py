"""The solutions' numbers, recomputed: arithmetic directly, the balancing term's gradient by autograd, and the
exercises' runs from their cache (`reference`)."""
import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from moe import MOE  # noqa: E402


def test_counts():
    expert = 2 * 1024 * 512
    assert expert == 1_048_576 and 64 * expert + 1024 * 64 == 67_174_400
    assert 4 * expert + 1024 * 64 == 4_259_840 and round(100 * 4_259_840 / 67_174_400, 1) == 6.3
    dense = 2 * 1024 * 4096
    assert dense == 8_388_608 and round(67_174_400 / dense, 1) == 8.0 and round(4_259_840 / dense, 2) == 0.51


def test_balancing_values():
    shares = [0.37, 0.36, 0.09, 0.04, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01] + [0.0] * 6
    assert round(sum(s * s for s in shares), 4) == 0.2797 and round(16 * sum(s * s for s in shares), 2) == 4.48
    assert 16 * 16 * (1 / 16) ** 2 == 1 and 16 * 1.0 == 16


def test_capacity():
    even = 1024 * 2 // 16
    assert even == 128 and [round(f * even) for f in (1.0, 1.25, 2.0)] == [128, 160, 256]
    assert round(1.36 * even) - 160 == 14 and round(5.01 * even) - 160 == 481 and round(481 / 641, 2) == 0.75


def test_gradient_of_the_balancing_term():
    torch.manual_seed(0)
    E, N, alpha = 5, 7, 0.3
    z = torch.randn(N, E, requires_grad=True)
    f = torch.rand(E)
    f = f / f.sum()  # held constant, as the top-k choice is
    p = z.softmax(-1)
    (alpha * E * (f * p.mean(0)).sum()).backward()
    with torch.no_grad():
        formula = alpha * E / N * p * (f - (p * f).sum(-1, keepdim=True))
    assert torch.allclose(z.grad, formula, atol=1e-7)
    even = torch.full((E,), 1 / E)
    assert torch.allclose(p * (even - (p * even).sum(-1, keepdim=True)), torch.zeros(N, E), atol=1e-7)


def test_problem_arithmetic():
    assert round(0.37 * 16, 1) == 5.9 and round(0.31 * 16, 1) == 5.0
    assert round((1.48 + 1.36) / 2, 2) == 1.42 and round((2.14 + 5.01) / 2, 2) == 3.58
    assert round(0.113 * 16, 2) == 1.81 and round(0.114 * 16, 2) == 1.82
    assert round(0.096 * 16, 2) == 1.54 and round(0.091 * 16, 2) == 1.46 and round(0.151 * 16, 2) == 2.42
    assert round(171_264 / 637_568, 2) == 0.27


def effective(shares):
    return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)


@pytest.mark.reference
def test_top1_and_switch():
    from moe import run
    from probes import switch

    plain = run(1, experts=16, top_k=1, aux_coef=0.01)
    assert round(plain["val"], 3) == 3.350 and plain["parameters"] == 1_165_952
    assert round(switch(1)["val"], 3) == 3.258 and switch(1)["parameters"] == 1_165_952


@pytest.mark.reference
def test_equal_seconds():
    from moe import run

    dense = run(1, steps=3000, ff_mult=4)
    assert round(dense["val"], 3) == 3.066 and round(dense["seconds"], 1) == 70.3
    assert round(run(1, **MOE)["val"], 3) == 3.084 and dense["val"] < run(1, **MOE)["val"]


@pytest.mark.reference
def test_bias_balancing():
    from bias import balanced_by_bias

    r = balanced_by_bias(1)
    assert round(r["val"], 3) == 3.086
    assert [round(effective(r["load"][-1][layer]), 1) for layer in (0, 1)] == [15.8, 15.9]
    assert round(effective(r["load"][r["steps"].index(50)][1]), 1) == 10.0
    late = [load for step, load in zip(r["steps"], r["load"], strict=True) if step >= 500]
    assert [round(100 * max(max(load[layer]) for load in late), 1) for layer in (0, 1)] == [10.1, 15.1]
    assert round(min(min(b) for b in r["bias"]), 3) == 0.012 and round(max(max(b) for b in r["bias"]), 3) == 0.076


@pytest.mark.reference
def test_information_bias():
    import mi_bias

    out = io.StringIO()
    with redirect_stdout(out):
        mi_bias.main()
    text = out.getvalue()
    assert "405,568 tokens in 133 documents" in text
    assert "plug-in I(expert; subject | token) 0.0585 bits, Miller-Madow bias 0.0145" in text
    assert "0.0293 bits, Miller-Madow bias 0.0145" in text
