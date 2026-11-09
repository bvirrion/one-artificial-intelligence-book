"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "17-cnn-architectures-and-residual-connections"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_1():
    text = run("stacks.py")
    for k, depth, pct in ((5, 2, 39), (7, 3, 81), (11, 5, 169)):
        large, small = k * k * 4096, depth * 9 * 4096
        assert f"{large:7d}" in text and f"{small:7d}" in text and f"+{pct}%" in text
        assert round(100 * (large / small - 1)) == pct
    assert "102\\,400 against 73\\,728, 39\\,\\% more" in SOL and "495\\,616 against 184\\,320, 169\\,\\% more" in SOL


def test_exercise_2():
    text = run("heads.py")
    for side, head, total in ((28, 15690, 20490), (64, 81930, 86730), (224, 1003530, 1008330)):
        assert f"flattened head {head:9d} of {total:9d} parameters; averaged head 330" in text
        assert 32 * (side // 4) ** 2 * 10 + 10 == head and total - head == 4800
    assert [round(100 * h / t, 1) for h, t in ((15690, 20490), (81930, 86730), (1003530, 1008330))] == [76.6, 94.5, 99.5]
    assert "15\\,690 of 20\\,490 at 28 (77\\,\\%), 81\\,930 of 86\\,730 at 64 (94\\,\\%)" in SOL


def test_weekend_problem_counts():
    text = run("paths.py")
    assert "L =  9: 512 paths; length mean 4.5, sd 1.50; share of length <= L/3: 0.254" in text
    assert "L = 54: 18,014,398,509,481,984 paths; length mean 27.0, sd 3.67; share of length <= L/3: 0.010" in text
    assert "L = 9, paths by length 0..9: 1 9 36 84 126 126 84 36 9 1" in text
    assert "L = 54: share of paths with 5-17 blocks: 0.0045" in text
    assert sum(math.comb(54, k) for k in range(5, 18)) / 2**54 == pytest.approx(0.0045, abs=5e-5)
    assert f"{0.8**54:.0e}" == "6e-06" and "$0.8^{54} \\approx 6\\times10^{-6}$" in SOL
    drops_plain = [0.100, 0.099, 0.309, 0.104, 0.101, 0.143, 0.152]
    drops_res = [0.742, 0.820, 0.844, 0.824, 0.819, 0.822, 0.861]
    assert round(100 * sum(drops_plain) / 7, 1) == 14.4 and round(100 * sum(drops_res) / 7, 1) == 81.9
    assert round(100 * sum(drops_res) / 7 / 0.869) == 94 and round(100 * sum(drops_plain) / 7 / 0.838) == 17
    assert "keeps 94\\,\\% of the residual network's test accuracy on average, against 17\\,\\%" in SOL
    assert round(0.869 - 0.861, 3) == 0.008 and round((2**21) ** 0.5) == 1448


def test_exercise_7_and_interview_5():
    sol = SOL
    for phrase in ("$3.0\\times10^{-4}$ against $2.7\\times10^{-2}$", "$7.7\\times10^{-21}$ against $2.6\\times10^{-2}$",
                   "$3.1\\times10^{-4}$", "logits of standard deviation 240"):
        assert phrase in sol


@pytest.mark.reference
def test_exercise_7_run():
    text = run("no_norm_grads.py")
    for line in ("plain  8 default   : logits std 1.0e-01; block gradients, first 3.0e-04, middle 4.2e-03, last 2.7e-02",
                 "plain  8 Kaiming   : logits std 7.1e-01; block gradients, first 1.5e+00, middle 1.1e+00, last 1.1e+00",
                 "plain 44 default   : logits std 1.1e-01; block gradients, first 7.7e-21, middle 2.9e-11, last 2.6e-02",
                 "plain 44 Kaiming   : logits std 3.1e-04; block gradients, first 1.3e-03, middle 1.6e-03, last 3.7e-02",
                 "residual 44 default: logits std 1.4e-01; block gradients, first 1.6e-03, middle 6.0e-03, last 3.1e-02",
                 "residual 44 Kaiming: logits std 2.4e+02; block gradients, first 1.5e+03, middle 1.0e+03, last 2.0e+03"):
        assert line in text


@pytest.mark.reference
def test_exercise_3():
    text = run("identity_check.py")
    assert "as built:            largest change 0.0e+00" in text
    assert "without the eps fix: largest change 4.1e-05" in text
    assert "on signed input:     largest change 3.8e+00" in text
    assert round(4.1 * (1 - 1 / (1 + 1e-5)), 7) == pytest.approx(4.1e-5, rel=0.01)


@pytest.mark.reference
def test_exercises_5_6_8():
    text = run("zero_start.py")
    assert "one  start: change at the start 0.35 to 1.12;  44 layers trained, training loss 0.301" in text
    assert "zero start: change at the start 0.00 to 0.00;  44 layers trained, training loss 0.311" in text
    text = run("drop_many.py")
    assert "plain    7 droppable blocks; mean accuracy with k dropped, k = 0 to 7: " \
           "0.838 0.137 0.110 0.110 0.111 0.101 0.107 0.071" in text
    assert "residual 7 droppable blocks; mean accuracy with k dropped, k = 0 to 7: " \
           "0.868 0.827 0.761 0.505 0.431 0.230 0.181 0.113" in text
    assert round(100 * 0.827 / 0.868) == 95 and round(100 * 0.505 / 0.868) == 58
    text = run("preact.py")
    assert "post-activation 44 layers: last 100 steps 0.301, all training images 0.301" in text
    assert "pre-activation  44 layers: last 100 steps 0.318, all training images 0.288" in text


@pytest.mark.reference
def test_exercise_4():
    text = run("seeds.py")
    for line in ("plain     8 layers  training loss 0.345 0.302 0.322   mean 0.323 +- 0.022",
                 "plain    44 layers  training loss 1.000 0.831 1.357   mean 1.063 +- 0.269",
                 "residual  8 layers  training loss 0.342 0.307 0.382   mean 0.344 +- 0.037",
                 "residual 44 layers  training loss 0.301 0.327 0.322   mean 0.316 +- 0.014"):
        assert line in text
    assert "mean $1.063 \\pm 0.269$" in SOL and "residual at 44 layers $0.316 \\pm 0.014$" in SOL
