"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.schedules import warmup_cosine

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def cosine(step, lr=0.1, total=1570):
    return 0.5 * lr * (1 + math.cos(math.pi * step / total))


def test_exercises_1_and_2():
    assert sum(0.1 * (s + 1) / 157 for s in range(157)) == pytest.approx(7.9)
    assert sum(cosine(s, total=1413) for s in range(1413)) == pytest.approx(70.70)
    assert sum(cosine(s) for s in range(1570)) == pytest.approx(78.55)
    assert "78.60" in out("s07_warmup_cosine") and 1413 // 471 == 3
    assert 0.1 * 0.3**3 == pytest.approx(0.0027)
    assert 471 * (0.1 + 0.03 + 0.009) == pytest.approx(65.47, abs=5e-3) and 157 * 0.0027 == pytest.approx(0.42, abs=5e-3)
    assert "step decay from 0.1       65.89" in run("audit.py")


def test_exercises_5_6():
    text = run("resume.py")
    for line in ("step 471: lr 0.08830", "no state loaded:   lr 0.00064", "state loaded:      lr 0.00064  (last_epoch 471)",
                 "one step later:             lr 0.08823", "both states loaded:         lr 0.08830"):
        assert line in text
    assert warmup_cosine(472, 1570, 157, 0.1) == pytest.approx(0.08823, abs=5e-6)
    text = run("record_lr.py")
    assert "first three used 0.010 0.020 0.030  largest gap to the plan 0.0000  test passes" in text
    assert "first three used 0.020 0.030 0.040  largest gap to the plan 0.0100  test FAILS" in text


@pytest.mark.reference
def test_exercises_3_4_7_8():
    text = run("linear_scaling.py")
    assert "batch  64  lr 0.03  steps 1570  training loss 0.317  test 0.836" in text
    assert "batch 256  lr 0.03  steps  400  training loss 0.391  test 0.832" in text
    assert "batch 256  lr 0.12  steps  400  training loss 0.333  test 0.829" in text
    text = run("range_other.py")
    assert "lowest loss at lr 0.0070; test at lowest / 10: 0.827, at lowest: 0.837" in text
    assert "lowest loss at lr 0.0451; test at lowest / 10: 0.837, at lowest: 0.827" in text
    text = run("adam_first_steps.py")
    assert "0: 2.36 / 0.0948   1: 24.25" in text and "0: 2.36 / 0.0006" in text
    assert math.sqrt(2 / 256) == pytest.approx(0.088, abs=5e-4) and 0.01 / math.sqrt(2 / 256) == pytest.approx(0.113, abs=5e-4)
    assert 0.0948 / 157 == pytest.approx(0.0006, abs=5e-5)
    text = run("equal_area.py")
    assert "constant 0.05    area  78.5  training loss 0.305 +- 0.028  test 0.8370 +- 0.0068" in text
    assert "cosine from 0.1  area  78.5  training loss 0.274 +- 0.008  test 0.8511 +- 0.0009" in text


@pytest.mark.reference
def test_exercise_7_change_is_the_sign_step_on_weights_that_moved():
    import torch
    from lab.images import load_fashion
    from lab.nets import init_kaiming
    from torch import nn
    from torch.nn import functional as F

    train_x, train_y, _, _ = load_fashion()
    x, y = train_x[:10000].flatten(1), train_y[:10000]
    torch.manual_seed(0)
    layers, width = [], 784
    for _ in range(8):
        layers += [nn.Linear(width, 256), nn.ReLU()]
        width = 256
    model = init_kaiming(nn.Sequential(*layers, nn.Linear(256, 10)))
    batch = torch.randperm(10000).split(64)[0]
    F.cross_entropy(model(x[batch]), y[batch]).backward()
    weight = model[8].weight
    predicted = 0.01 * math.sqrt((weight.grad != 0).sum().item()) / weight.norm().item()
    assert predicted == pytest.approx(0.0948, abs=5e-4)
    assert round((weight.grad != 0).float().mean().item(), 2) == 0.70


def test_weekend_problem():
    text = run("audit.py")
    for row in ("constant 0.03             47.10        0.100        0.400        0.500",
                "cosine from 0.1           78.55        0.198        0.620        0.182",
                "warmup + cosine           78.60",
                "intended, per epoch       94.20",
                "bug, per batch             0.60        1.000        0.000        0.000",
                "scheduler never stepped    1.00",
                "step decay from 0.1       65.89        0.238        0.619        0.142",
                "bug area / intended area: 0.0064"):
        assert row in text
    assert 0.03 * 1570 == pytest.approx(47.1) and 0.1 * 1571 / 2 == pytest.approx(78.55)
    assert 157 * (0.1 + 0.05 * (9 + 1)) == pytest.approx(94.2)
    assert 0.142 * 65.89 == pytest.approx(9.4, abs=0.05) and 0.182 * 78.55 == pytest.approx(14.3, abs=0.05)
    assert 0.1 + 0.05 * sum(1 + math.cos(math.pi * k / 9) for k in range(9)) == pytest.approx(0.6)
    assert 0.1 / 157 == pytest.approx(0.000637, abs=5e-7) and 1570 * 0.1 / 157 == pytest.approx(1.0)
    assert sum(cosine(s) for s in range(628, 785)) == pytest.approx(9.08, abs=5e-3)
    assert sum(cosine(s, total=785) for s in range(628, 785)) == pytest.approx(0.51, abs=5e-3)
    assert cosine(628) == pytest.approx(0.065, abs=5e-4) and cosine(784) == pytest.approx(0.050, abs=5e-4)
    plan = [warmup_cosine(s // 157, 10, 1, 0.1) for s in range(200)]
    assert sum(plan) == pytest.approx(20.0)
    assert 0.8511 - 0.8468 == pytest.approx(0.004, abs=5e-4)
