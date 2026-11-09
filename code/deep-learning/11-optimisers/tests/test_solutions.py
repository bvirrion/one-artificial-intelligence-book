"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def test_exercises_1_and_2():
    assert 0.1 / math.sqrt(0.001) == pytest.approx(3.16, abs=5e-3)
    assert 1 - 0.9**10 == pytest.approx(0.651, abs=5e-4) and 1 - 0.999**10 == pytest.approx(0.00996, abs=5e-6)
    assert (1 - 0.9**10) / math.sqrt(1 - 0.999**10) == pytest.approx(6.53, abs=5e-3)
    assert 1 - 0.1**2 == pytest.approx(0.99)
    assert math.log(2) / -math.log(0.9) == pytest.approx(6.6, abs=0.05)
    assert math.log(2) / -math.log(0.999) == pytest.approx(693, abs=0.5)
    assert out("s04_ema").count("3.874") == 2


def test_exercises_3_4_5():
    text = run("param_groups.py")
    assert "weight_decay 0.1: 2 tensors, 4736 numbers" in text and "weight_decay 0.0: 4 tensors, 202 numbers" in text
    assert 64 * 64 + 64 * 10 == 4736
    text = run("stability.py")
    assert "largest stable lr 2.000" in text and "3.000" in text and "3.800" in text
    assert 1.9 / 50 * 50 == pytest.approx(1.9)
    text = run("scale.py")
    assert "0.001442" in text and "1.441795" in text and text.count("0.010000") == 2


@pytest.mark.reference
def test_exercise_6():
    text = run("adagrad_steps.py")
    assert "0.858  0.257  0.041  0.005" in text and "8.529" in text
    train_x, train_y, _, _ = load_digits()
    x = train_x.flatten(1)
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    F.cross_entropy(model(x), train_y).backward()
    g = model[0].weight.grad
    zero = g == 0
    assert zero.sum().item() == 580 and round(zero.float().mean().item(), 3) == 0.142
    assert (x.abs().sum(0) == 0).sum().item() > 0 and (g.abs().sum(1) == 0).sum().item() > 0
    active = (model[0](x) > 0).float()
    touched = active.T @ (x != 0).float()
    assert torch.equal(touched == 0, zero)
    assert 10 * (1 - 0.1416015625) == pytest.approx(8.58, abs=5e-3)
    step = (0.01 * g / (0.1 * g.abs() + 1e-8)).abs().mean().item() / 0.01
    assert step == pytest.approx(8.529, abs=1e-3)


@pytest.mark.reference
def test_exercise_7_and_8():
    text = run("eps.py")
    assert "eps 1: loss 2.118" in text and "eps 0.001: loss 0.009  test 0.987  median sqrt(v) 1.80e-04" in text
    assert "4.25e-04" in text
    text = run("reddi_steps.py")
    assert "-0.00073" in text and "+0.00263" in text and "+0.00190" in text
    assert 0.99**100 == pytest.approx(0.37, abs=5e-3) and math.sqrt(0.99**100) == pytest.approx(0.61, abs=5e-3)
    assert 1010 - 100 * 10 == 10


def test_weekend_problem():
    text = run("heavy_ball.py")
    for row in ("   10                 0.81818       0.81818                      0.51949          0.51949           71"
                "          27",
                "  100                 0.98020       0.98020                      0.81818          0.81818          709"
                "          95",
                " 1000                 0.99800       0.99800                      0.93869          0.93869         7082"
                "         321"):
        assert row in text
    assert "momentum 0.0: diverges" in text and "momentum 0.6: diverges" in text
    assert "momentum 0.8: 126" in text and "momentum 0.9: 264" in text
    start = math.log(math.sqrt(2) * 1e6)
    assert start == pytest.approx(14.16, abs=5e-3)
    assert -math.log(0.98020) == pytest.approx(0.0200, abs=5e-5) and round(start / -math.log(99 / 101)) == 708
    assert -math.log(9 / 11) == pytest.approx(0.2007, abs=5e-5) and round(start / -math.log(9 / 11)) == 71
    assert round(start / -math.log(math.sqrt(0.8))) == 127 and round(start / -math.log(math.sqrt(0.9))) == 269
    assert -math.log(math.sqrt(0.8)) == pytest.approx(0.1116, abs=5e-5)
    assert -math.log(math.sqrt(0.9)) == pytest.approx(0.0527, abs=5e-5)
    assert 1 - 400 / 121 == pytest.approx(-2.31, abs=5e-3) and 400 / 121 == pytest.approx(3.306, abs=5e-4)
    assert (9 / 11) ** 2 == pytest.approx(0.669, abs=5e-4) and 2 * (1 + (9 / 11) ** 2) == pytest.approx(3.339, abs=5e-4)
    for kappa, ratio in ((10, 2.6), (100, 7.5), (1000, 22.1), (10000, 65.9)):
        assert f"ratio {ratio}" in out("s02_momentum")
        assert 0.6 < ratio / math.sqrt(kappa) < 0.85
    assert 0.81818 == pytest.approx((math.sqrt(100) - 1) / (math.sqrt(100) + 1), abs=5e-6)


def test_interview_answers():
    assert 2 * 4 * 7e9 / 1e9 == 56 and 4 * 7e9 / 1e9 == 28 and 56 + 28 + 28 == 112
    assert "7.48 13.48" in out("s07_no_correction")
