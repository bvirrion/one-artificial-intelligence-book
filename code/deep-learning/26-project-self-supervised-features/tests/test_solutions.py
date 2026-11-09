"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "26-project-self-supervised-features"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def log_cross(n0, n1, g0, g1):
    return n0 * (n1 / n0) ** (g0 / (g0 - g1))


@pytest.mark.reference
def test_exercise_1_missing_classes():
    text = run("missing.py")
    for line in ("  10                      0.9740   0.9718   2.1032",
                 "  30                      0.1375   0.1398   0.1447",
                 "  50                      0.0111   0.0099   0.0099"):
        assert line in text
    assert "0.9740 and 0.9718 at $n = 10$" in SOL and "0.1375 and 0.1398 at 30" in SOL
    assert "2.1032 at $n = 10$" in SOL and "0.1447 at 30 and 0.0099 at 50" in SOL
    assert "[375, 355, 388, 371, 374, 361, 407, 369]" in text and "between 355 and 407" in TEX


def test_exercise_2_control_spread():
    assert round(math.sqrt(7 / 512), 3) == 0.117 and "a standard deviation of 0.117" in SOL
    assert round(1 - (7 / 8) ** 8 - 8 / 8 * (7 / 8) ** 7, 3) == 0.264 and "probability $1 - (7/8)^8 - (7/8)^7 = 0.264$" in SOL
    m = math.ceil((2.33 * math.sqrt(7 / 512) / 0.05) ** 2)
    assert m == 30 and "so $m \\ge 30$" in SOL
    assert round(0.05 / (math.sqrt(7 / 512) / math.sqrt(50)), 1) == 3.0 and "3.0 standard deviations" in SOL


def test_exercise_3_and_problem_2_break_even():
    assert round(0.049 / 0.145, 3) == 0.338
    assert round(log_cross(30, 100, 0.049, -0.096), 1) == 45.1
    assert "$n^\\star = 30 \\cdot (10/3)^{0.338} = 45.1$" in SOL
    assert "VICReg,  seed 2   +0.049  -0.096" in out("s09_curve")
    assert round(30 + 70 * 0.049 / 0.145, 1) == 53.7 and "$30 + 70 \\cdot 0.338 = 53.7$" in SOL


@pytest.mark.reference
def test_exercise_4_balanced():
    text = run("balanced.py")
    for row in (("untrained", 32, "0.204", "0.209"), ("InfoNCE", 32, "0.464", "0.499"),
                ("VICReg", 104, "0.757", "0.768")):
        name, n, a, b = row
        assert f"{name:24s}{n:6d}   {a}      {b}" in text
        assert f"{name} & {n} & {a} & {b}" in SOL


@pytest.mark.reference
def test_exercise_5_pixel_dip():
    text = run("pixel_dip.py")
    assert "400 steps, decay 1e-3 (the probe)     0.250   0.267   0.205   0.189" in text
    assert "decay 1                               0.210   0.274   0.239   0.272" in text
    assert "& 0.210 & 0.274 & 0.239 & 0.272" in SOL and "27.4\\,\\% at 1\\,000 labels and 27.2\\,\\% at 3\\,000" in SOL


@pytest.mark.reference
def test_exercise_6_tuned_on_test():
    text = run("tuned_on_test.py")
    assert "  1      10   0.412   0.412   0.382" in text and "the chosen score falls by 0.002" in text
    assert "falls by -0.003" in text and "rise by 0.003 when chosen on 300" in SOL
    assert "three points above the default's 38.2\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_7_and_problem_13_start():
    text = run("start.py")
    assert "  100   -0.046  -0.016  -0.068   -0.043   0 of 3" in text
    assert "  3000   -0.003  +0.060  +0.005   +0.021   2 of 3" in text
    assert "mean & $-0.001$ & $-0.043$ & $+0.007$ & $-0.003$ & $+0.021$" in SOL
    assert "$-0.001$, $-0.043$, $+0.007$, $-0.003$ and $+0.021$ at 30 to 3\\,000 labels" in SOL


@pytest.mark.reference
def test_exercise_8_and_problem_17_pool_size():
    text = run("pool_size.py")
    assert "1,000 from the pool             0.508   0.717   0.780   0.815   0.832   0.932 0.682 0.831" in text
    assert "3,000, the labelled images      0.526   0.731   0.798   0.835   0.852" in text
    assert "10,000, the pool                0.527   0.754   0.834   0.866   0.877   0.861 0.836 0.901" in text
    assert round(0.866 - 0.815, 3) == 0.051 and round(0.527 - 0.508, 3) == 0.019
    assert "costs VICReg 5.1 points at 1\\,000 labels and 1.9 at 30" in SOL
    assert "read 93.2, 68.2 and 83.1\\,\\%" in SOL and "0.835 with 3\\,000 images and 0.815 with 1\\,000" in TEX
    assert round(0.866 + 0.051, 2) == 0.92 and "about 0.92 at 1\\,000 labels and 0.55 at 30" in SOL


def test_problem_part_1_reading_the_curve():
    vicreg = [0.527, 0.754, 0.834, 0.866, 0.877]
    infonce = [0.444, 0.672, 0.765, 0.781, 0.799]
    scratch = [0.605, 0.909, 0.933, 0.956, 0.943]
    v = [round(s - x, 3) for s, x in zip(scratch, vicreg, strict=True)]
    i = [round(s - x, 3) for s, x in zip(scratch, infonce, strict=True)]
    assert (min(v), max(v), min(i), max(i)) == (0.066, 0.155, 0.144, 0.237)
    assert "by 6.6 to 15.5 points for VICReg and by 14.4 to 23.7 for InfoNCE" in SOL
    assert round(30 * (10 / 3) ** ((0.866 - 0.605) / (0.909 - 0.605))) == 84
    assert round((0.866 - 0.605) / (0.909 - 0.605), 3) == 0.859 and "(10/3)^{0.859} = 84$ labels" in SOL
    assert round(30 * (10 / 3) ** ((0.605 - 0.527) / (0.754 - 0.527))) == 45
    assert round((0.605 - 0.527) / (0.754 - 0.527), 3) == 0.344 and "(10/3)^{0.344} = 45$ labels" in SOL
    assert round(1_000 / 84) == 12 and "about twelve times as many" in SOL


def test_problem_part_2_how_sure():
    assert round(math.sqrt(0.6 * 0.4 / 3_000), 4) == 0.0089 and "= 0.0089$" in SOL
    g = [-0.017, -0.266, 0.049]
    m, s = statistics.mean(g), statistics.stdev(g)
    assert (round(m, 3), round(s, 3), round(s / 3 ** 0.5, 3)) == (-0.078, 0.166, 0.096)
    assert (round(m - 4.30 * 0.096, 2), round(m + 4.30 * 0.096, 2)) == (-0.49, 0.33)
    assert "$-0.078 \\pm 4.30 \\cdot 0.096 = [-0.49, 0.33]$" in SOL
    g = [-0.105, -0.113, -0.052]
    m, s = statistics.mean(g), statistics.stdev(g)
    lo, hi = m - 4.30 * s / 3 ** 0.5, m + 4.30 * s / 3 ** 0.5
    assert (round(m, 3), round(s, 3), round(s / 3 ** 0.5, 3), round(lo, 3), round(hi, 3)) == (
        -0.090, 0.033, 0.019, -0.172, -0.008)
    assert "interval $[-0.172, -0.008]$" in SOL
    assert math.ceil((2 * 0.1661 / 0.05) ** 2) == 45 and "$m \\ge 45$ seeds" in SOL


def test_problem_part_3_costs():
    vicreg, scratch = (253 + 210 + 210) / 3, 93.0
    assert round(vicreg) == 224 and round(vicreg / scratch, 1) == 2.4
    assert round(673 / scratch, 1) == 7.2 and "about seven runs from scratch" in SOL
    assert 1_000 - 84 == 916 and round(224 - 93) == 131 and "$916c < -131$" in SOL


def test_problem_part_4_and_the_architecture_share():
    assert round(41.5 - 12.5, 1) == 29.0 and round(86.6 - 12.5, 1) == 74.1
    assert round(29.0 / 74.1, 2) == 0.39 and round(74.1 - 29.0, 1) == 45.1
    assert "29.0 of the 74.1 points, 39\\,\\%" in SOL and "of VICReg's 74.1 points above chance, 29.0" in TEX
    assert round(75.5 - 48.4, 1) == 27.1 and round(87.8 - 80.4, 1) == 7.4 and "by 27.1 and 7.4 points" in SOL
