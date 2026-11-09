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
SOL = " ".join((ROOT / "parts/deep-learning/solutions/15-project-an-image-classifier-twice.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_3():
    text = run("wrong_type.py")
    for line in ("numpy integers  runs, output dtype float64", "list            runs, output dtype float64",
                 "torch tensor    TypeError: unsupported operand type(s) for @: 'Tensor' and 'Tensor'",
                 "wrapped first:  float64, the same numbers: True"):
        assert line in text


def test_weekend_problem():
    micro, torch = [0.8189, 0.8249, 0.8132, 0.8328, 0.8278], [0.8217, 0.8209, 0.7992, 0.8326, 0.8245]
    spread = statistics.stdev(micro), statistics.stdev(torch)
    assert round(100 * spread[0], 2) == 0.77 and round(100 * spread[1], 2) == 1.24
    assert round(100 * math.sqrt(spread[0] ** 2 / 5 + spread[1] ** 2 / 5), 2) == 0.65
    assert "a standard error of $0.0081/\\sqrt 8 = 0.0029$" in SOL and round(0.0081 / math.sqrt(8), 4) == 0.0029
    assert round(0.0074 / math.sqrt(8), 4) == 0.0026 and round(0.0023 / math.sqrt(8), 4) == 0.0008
    assert "Only Kaiming, at 13 standard errors" in SOL and round(0.0103 / (0.0023 / math.sqrt(8))) == 13
    assert "Kaiming $-0.0103$, 94\\,\\%; the order $-0.0007$, 6\\,\\%" in SOL
    assert round(100 * 0.0103 / 0.0110) == 94 and round(100 * 0.0007 / 0.0110) == 6
    assert "$\\sqrt{0.0026^2 + 0.0008^2 + 0.0029^2} = 0.0040$" in SOL
    assert round(math.sqrt(0.0026**2 + 0.0008**2 + 0.0029**2), 4) == 0.0040
    assert "the order $+0.73$ (60\\,\\%), Kaiming $+0.48$ (40\\,\\%)" in SOL
    assert round(100 * 0.73 / 1.21) == 60 and round(100 * 0.48 / 1.21) == 40
    assert "$n = (2 \\times 0.0074/0.0007)^2 \\approx 447$ seeds" in SOL and round((2 * 0.0074 / 0.0007) ** 2) == 447


@pytest.mark.reference
def test_exercises_1_and_7():
    text = run("seeds.py")
    assert "micro  mean 0.8276   spread 0.0070" in text and "torch  mean 0.8162   spread 0.0128" in text
    assert "gap +0.0114   its standard error 0.0046   ratio +2.47" in text
    assert "a ratio of 2.47" in SOL and "standard error of 0.46" in SOL
    assert round((2 * math.sqrt((0.70**2 + 1.28**2)) / 0.37) ** 2) == 62 and "\\approx 62$ seeds" in SOL
    text = run("order_spread.py")
    assert "loss              mean +0.0011   spread 0.0079   standard error 0.0018   ratio +0.64" in text
    assert "accuracy, points  mean +0.0630   spread 1.4461   standard error 0.3234   ratio +0.19" in text
    assert "a standard error of $1.54/\\sqrt 8 = 0.54$, a ratio of 1.35" in SOL
    assert round(1.54 / math.sqrt(8), 2) == 0.54 and round(0.73 / 0.54, 2) == 1.35


@pytest.mark.reference
def test_exercises_2_and_5():
    text = run("first_step.py")
    assert "torch.float32  largest relative gradient gap by tensor: 2.3e-07 1.0e-07 4.0e-07 1.4e-07" in text
    assert "torch.float64  largest relative gradient gap by tensor: 4.1e-16 3.0e-16 3.7e-16 3.0e-16" in text
    assert round(math.log2(2**-24 / 2**-53)) == 29
    text = run("chaos.py")
    assert "nudge 1e-07: loss gap at steps 1, 10, 100, 468: 5.2e-09 6.5e-10 1.3e-09 1.6e-10   largest 1.2e-08" in text
    assert "nudge 1e-12: loss gap at steps 1, 10, 100, 468: 5.2e-14 6.2e-15 1.3e-14 1.9e-15   largest 1.2e-13" in text


@pytest.mark.reference
def test_exercises_4_6_8():
    text = run("tolerance.py")
    for line in ("as written           largest relative gap from PyTorch in float32 3.9e-04",
                 "eps 2e-8             largest relative gap from PyTorch in float32 3.9e-02",
                 "beta2 0.998          largest relative gap from PyTorch in float32 3.0e-02"):
        assert line in text
    text = run("where_time.py")
    for name in ("<lambda>", "step", "backward", "__matmul__", "direction"):
        assert f" {name} " in text, name
    text = run("kaiming_why.py")
    assert "default  weight std 0.0206   mean squared hidden output 0.0316" in text
    assert "kaiming  weight std 0.0504   mean squared hidden output 0.2122" in text
    assert "kaiming minus default, last epoch's loss, 8 seeds: -0.0104 +- 0.0009" in text
    assert round(1 / math.sqrt(3 * 784), 4) == 0.0206 and round(math.sqrt(2 / 784), 4) == 0.0505
