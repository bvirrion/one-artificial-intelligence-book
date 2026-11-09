"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/08-large-batches-and-learning-rates.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    assert [25 * b for b in (32, 128, 512, 2048)] == [800, 3_200, 12_800, 51_200] and 51_200 // 800 == 64
    assert round(5.555 - 5.541, 3) == 0.014 and "buys 0.014" in SOL


def test_exercise_2():
    g = torch.randn(10_000, dtype=torch.float32)
    v4, v1 = torch.zeros_like(g), torch.zeros_like(g)
    w4, w1 = torch.ones_like(g), torch.ones_like(g)
    for _ in range(20):
        v4, v1 = 0.9 * v4 + 4 * g, 0.9 * v1 + g
        w4, w1 = w4 - 0.25 * v4, w1 - 1.0 * v1
    assert torch.equal(w4, w1)  # a power of two: exact
    v3, w3, v1, w1 = torch.zeros_like(g), torch.ones_like(g), torch.zeros_like(g), torch.ones_like(g)
    for _ in range(20):
        v3, v1 = 0.9 * v3 + 3 * g, 0.9 * v1 + g
        w3, w1 = w3 - 0.25 * v3, w1 - 0.75 * v1
    assert not torch.equal(w3, w1) and (w3 - w1).abs().max() < 1e-5 * w1.abs().max()  # rounding only


def test_exercise_3():
    assert round(2 / 0.172, 1) == 11.6 and round(2 / 1.393, 2) == 1.44 and "1.44" in SOL and "11.6" in SOL
    assert round(1 / (1 - 0.9)) == 10 and 1 + 0.9 == 1.9


@pytest.mark.reference
def test_exercise_4():
    text = script("no_momentum.py")
    assert "32   4.978   4.659   4.488     nan     nan     nan   4.0" in text
    assert "128   5.256   5.189   5.000     nan     nan     nan   4.0" in text
    assert "512   5.590   5.376   5.365   5.278     nan     nan   8.0" in text
    assert "best rates 4, 4 and 8" in SOL and "4.488 at 32, against 4.183" in SOL


@pytest.mark.reference
def test_exercise_5():
    text = script("warmup_edge.py")
    found = {(float(r), int(w)): v for r, w, v in re.findall(r"rate (\S+), warmup over\s+(\d+)% of the 25 steps: validation (\S+)", text)}
    assert [found[(2.0, w)] for w in (0, 25, 50, 100)] == ["5.171", "5.214", "5.237", "5.293"]
    assert [found[(4.0, w)] for w in (0, 25, 50)] == ["nan"] * 3 and found[(4.0, 100)] == "5.203"
    assert "5.171, 5.214, 5.237 and 5.293" in SOL and "5.203 with the last" in SOL


@pytest.mark.reference
def test_exercise_6():
    text = script("budget_steps.py")
    rows = {int(b): (float(s), float(e)) for b, s, e in re.findall(r"^\s+(\d+)\s+[\d,]+\s+(\S+)\s+(\S+)$", text, re.M)}
    assert rows == {32: (5.199, 4.583), 128: (4.990, 4.990), 512: (4.649, 5.269), 2048: (4.314, 5.702)}
    assert "5.199, 4.990, 4.649 and 4.314" in SOL and "4.583, 4.990, 5.269 and 5.702" in SOL


@pytest.mark.reference
def test_exercise_7():
    text = script("noise_scale.py")
    found = [(float(t), float(g), float(n)) for t, g, n in
             re.findall(r"tr\(Sigma\)\s+(\S+), \|G\|\^2\s+(\S+), noise scale\s+(\S+) windows", text)]
    assert [round(n) for _, _, n in found] == [20, 143, 165] and "20, 143 and 165 windows" in SOL
    trace, g2, _ = found[2]
    assert round(trace / 256, 3) == 0.011 and g2 == 0.0172
    assert round(1 - (trace / (g2 + trace / 256)) / (trace / g2), 1) == 0.4  # about forty per cent lower
    assert round(found[1][2] / found[0][2]) == 7 and round(found[2][2] / 30.1) == 5


@pytest.mark.reference
def test_exercise_8():
    text = script("edge.py")
    rows = {float(r): [float(v) for v in vals.split()] for r, vals in re.findall(r"^(\d\.\d\d)\s+(.*)$", text, re.M)}
    assert max(rows[0.5]) == 0.18 and max(rows[1.0]) == 0.37 and rows[2.0][:2] == [0.89, 0.92]
    assert rows[2.83][:2] == [2.20, 0.46] and min(rows[2.83][1:]) == 0.32 and max(rows[2.83][1:]) == 0.66
    assert "at most 0.18 and 0.37" in SOL and "It is 2.20 at step 5".lower() in SOL.lower() and "between 0.32 and 0.66" in SOL


def test_problem():
    text = script("ceiling.py")
    assert "seed 0: S0 =  47.3 steps, B* =   33.8" in text and "seed 2: S0 =  48.3 steps, B* =   25.8" in text
    assert "B* = 30.1 +- 2.3 (standard error over 3 seeds); S0 = 49.8" in text
    assert "t(B) = -0.19 ms + 0.1564 ms x B" in text and "t(P) = 3.55 ms + 1.94 ms x P" in text
    assert "= 1.31 +- 0.05" in text
    for phrase in ("$B^* = 30.1 \\pm 2.3$", "$1.31 \\pm 0.05$", "0.53, 0.54, 0.70 and 1.06", "0.53, 0.53 and 0.67"):
        assert phrase in SOL
    for model in ("0.53", "0.54", "0.70", "1.06"):
        assert f"= {model} s to target" in text
    assert round(118.5 / 512, 2) == 0.23 and round(40.4 / 256, 2) == 0.16
    b_star, a, b = 30.1, 3.55, 1.94
    assert round((a * b_star / (32 * b)) ** 0.5, 2) == 1.31
