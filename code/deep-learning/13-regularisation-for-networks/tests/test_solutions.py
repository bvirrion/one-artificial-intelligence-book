"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/13-regularisation-for-networks.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_exercises_1_and_3():
    text = run("dropout_moments.py")
    for line in ("p 0.2: mean 1.0004   variance 0.2497", "p 0.5: mean 1.0004   variance 1.0000",
                 "p 0.8: mean 0.9974   variance 3.9923   p/(1-p) 4.0000"):
        assert line in text
    assert "The variances are 0.2497, 1.0000 and 3.9923" in SOL
    text = run("smoothing_floor.py")
    assert "K   1000  eps 0.1  target 0.9001 / 0.000100  floor 1.0148  best gap 9.105" in text
    assert "K  50000  eps 0.1  target 0.9000 / 0.000002  floor 1.4070" in text
    assert "floor, is 1.0148" in SOL and "$\\log(0.9001/0.0001) = 9.105$" in SOL and "the floor is 1.407" in SOL
    assert math.log(0.9001 / 0.0001) == pytest.approx(9.105, abs=5e-4)


def test_weekend_problem_quadratic_part():
    text = run("ledger.py")
    assert "x   0.10   stopped 0.0952   penalised 0.0909   gap 0.0043" in text
    assert "x 100.00   stopped 1.0000   penalised 0.9901   gap 0.0099" in text
    assert "largest gap 0.2036 at x = 2.513" in text
    assert "The largest gap is 0.2036, at $x = 2.513$" in SOL
    assert "$x = \\log 2 = 0.693$" in SOL and round(math.log(2), 3) == 0.693
    gap = [1 - math.exp(-x / 100) - (x / 100) / (1 + x / 100) for x in range(1, 3000)]
    inside = [x / 100 for x, g in zip(range(1, 3000), gap, strict=True) if g > 0.05]
    assert round(min(inside), 2) == 0.44 and round(max(inside)) == 19
    assert "about $x = 0.44$ to 19" in SOL and "= 38\\,000$ steps" in SOL and 19 / 0.0005 == 38000
    assert "$n \\ge 2\\times(0.0056/0.0015)^2 = 27.9$: 28 seeds" in SOL and round(2 * (0.0056 / 0.0015) ** 2, 1) == 27.9
    assert "costs 9.2, at 0.1 it costs 2.3" in SOL and round(-math.log(1e-4), 1) == 9.2 and round(-math.log(0.1), 1) == 2.3


@pytest.mark.reference
def test_weekend_problem_ledger_part():
    text = run("ledger.py")
    for line in ("dropout 0.5     0.8038 0.0018  +0.0058  0.0026    +2.2", "shift           0.7818 0.0119  -0.0163  0.0059    -2.8",
                 "smoothing 0.1   0.8055 0.0013  +0.0075  0.0026    +2.9", "early stopping  0.7965 0.0055  -0.0015  0.0035    -0.4",
                 "smoothing 0.1   0.7220 0.0054  -0.2871  0.0297    -9.7", "early stopping  0.5956 0.0084  -0.4135  0.0298   -13.9"):
        assert line in text
    assert "$\\sqrt{0.0018^2/5 + 0.0056^2/5} = 0.0026$" in SOL
    assert round(math.sqrt(0.0018**2 / 5 + 0.0056**2 / 5), 4) == 0.0026
    assert "the ratios run from $-9.7$ to $-13.9$" in SOL


@pytest.mark.reference
def test_exercise_2_and_6():
    text = run("scale_at_test.py")
    assert "no scaling at test   test acc 0.798  test loss 1.966" in text
    assert "times 1 - p at test  test acc 0.797  test loss 0.642" in text
    assert "the test loss is 1.966" in SOL and "brings it to 0.642, at the same accuracy, 79.8 and 79.7" in SOL
    text = run("ece_bins.py")
    assert "smoothing 0.0: equal-width 5/10/20/50 bins 0.144 0.144 0.144 0.145   10 equal-count bins 0.144" in text
    assert "smoothing 0.1: equal-width 5/10/20/50 bins 0.039 0.039 0.045 0.046   10 equal-count bins 0.045" in text
    assert "moves from 0.039 to 0.046" in SOL and "about 0.007" in SOL


@pytest.mark.reference
def test_exercises_4_5():
    text = run("patience.py")
    assert "patience 1         train acc 0.814  test acc 0.748 +- 0.044" in text
    assert "stopped after [3, 7, 8, 7, 6]" in text
    assert "patience 2         train acc 0.857  test acc 0.775" in text
    for patience in (5, 10, 20):
        assert f"patience {patience:<2d}        train acc 0.918  test acc 0.797 +- 0.006  test loss 0.596 +- 0.008" in text
    assert "stopped after [28, 36, 35, 33, 29], best at [8, 16, 15, 13, 9]" in text
    assert "scores 74.8\\,\\% with a spread of 4.4 points" in SOL and "at 77.5\\,\\%" in SOL
    text = run("dropout_input.py")
    assert "hidden 0.5, input 0.2 train acc 0.953  test acc 0.803 +- 0.002  test loss 0.631" in text
    assert "hidden 0.5, input 0.5 train acc 0.920  test acc 0.800 +- 0.005  test loss 0.570" in text
    assert "80.4, 80.3 and 80.0\\,\\%" in SOL and "from 0.699 to 0.631 and 0.570" in SOL


@pytest.mark.reference
def test_exercises_7_8():
    text = run("mixup_alpha.py")
    assert "alpha 0.1: mean weight of the minor partner 0.058" in text
    assert "alpha 8.0: mean weight of the minor partner 0.402" in text
    assert "mixup 0.1          train acc 0.988  test acc 0.795" in text
    assert "mixup 8.0          train acc 0.946  test acc 0.784" in text
    assert "from 98.8\\,\\% at $\\alpha = 0.1$ to 94.6\\,\\% at $\\alpha = 8$, and the test accuracy from 79.5 to 78.4" in SOL
    text = run("more_data.py")
    assert "1000 none          train acc 0.989  test acc 0.796 +- 0.005  test loss 1.006" in text
    assert "1000 dropout 0.5   train acc 0.965  test acc 0.803 +- 0.001  test loss 0.702" in text
    assert "10000 none         train acc 0.932  test acc 0.854 +- 0.006  test loss 0.453" in text
    assert "10000 dropout 0.5  train acc 0.891  test acc 0.853 +- 0.002  test loss 0.415" in text
    assert "gained 5.8 points" in SOL and round(0.854 - 0.796, 3) == 0.058
