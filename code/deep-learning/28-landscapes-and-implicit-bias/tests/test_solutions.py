"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "28-landscapes-and-implicit-bias"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def numbers(line):
    return [float(c) for c in line.replace(",", "").split() if c.replace(".", "").replace("e-", "").replace("e+", "")
            .lstrip("-").isdigit()]


def test_exercise_1_quadratic():
    assert round(2 / 2.70, 3) == 0.741 and "$2/2.70 = 0.741$" in SOL
    assert round(50 * math.log(0.89), 2) == -5.83 and round(0.89 ** 50, 5) == 0.00295
    assert round(50 * math.log(1.16), 2) == 7.42 and round(1.16 ** 50, -1) == 1_670
    assert "0.89^{50} = e^{-5.83} = 0.00295" in SOL and "1.16^{50} = e^{7.42} = 1\\,670" in SOL


@pytest.mark.reference
def test_exercise_2_skip():
    text = run("skip.py")
    assert "plain                      0.4499           0.083             1.67             0.54" in text
    assert "with skips                 0.0504           0.962            38.45           154.55" in text
    assert 0.5 * (0.81 + 0.09) == pytest.approx(0.45)
    sys.path.insert(0, str(HERE / "steps"))
    from s01_path import test_y, y  # noqa: PLC0415
    p = torch.bincount(y, minlength=10).double() / len(y)
    assert round(0.5 * (1 - (p * p).sum().item()), 5) == 0.44987 and "0.44987" in SOL
    assert int(torch.bincount(test_y)[3]) == 33 and round(33 / 397, 3) == 0.083
    assert "33 of 397, the share of the 3s" in SOL and "$2/\\eta = 40$" in SOL


def test_exercise_3_ratios():
    values = [9.65551, 343.226, 34_107, 3.41049e6]
    ratios = [round(b / a, 1) for a, b in zip(values, values[1:], strict=False)]
    assert ratios == [35.5, 99.4, 100.0] and "35.5" in SOL and "99.4" in SOL
    assert round(3.41049e6 / 1e6, 2) == 3.41 and abs(100 * 3.41 - 343.226) / 343.226 < 0.01


@pytest.mark.reference
def test_exercise_4_eigen_slice():
    text = run("eigen_slice.py")
    assert "bottom eigenvector  0.1  0.01089     0.01078" in text and "0.01089" in SOL
    assert "bottom eigenvector  0.5  0.03840     0.00615" in text and "0.0384" in SOL and "$0.00615$" in SOL
    assert "top eigenvector     0.1  0.05139     0.05925" in text and "0.0593 against 0.0514" in SOL
    assert "top eigenvector     0.5  0.83234     1.21791" in text and "1.22 against 0.83" in SOL
    d1 = [numbers(line)[-2:] for line in text.splitlines() if line.startswith("d1")]
    errors = [abs(model - loss) / loss for loss, model in d1]
    assert [round(100 * e, 1) for e in errors[2:]] == [3.1, 6.3]
    assert "within 3.1\\,\\% at $t = 1$ and 6.3\\,\\% at $t = 2$" in SOL


@pytest.mark.reference
def test_exercise_5_power_rate():
    text = run("power_rate.py")
    assert "lambda_1 9.6555, lambda_2 8.3367, ratio 0.8634" in text
    table = [numbers(line) for line in text.splitlines()[2:]]
    constants = [round(r[1] / r[2], 1) for r in table]
    assert constants == [5.5, 17.5, 52.0, 58.2, 58.3]
    assert "5.5, 17.5 and 52" in SOL and "then 58 at 40 and 80" in SOL
    assert round(58 / (9.6555 - 8.3367)) == 44 and "\\approx 44" in SOL and round(1 / math.sqrt(44), 2) == 0.15


@pytest.mark.reference
def test_exercise_6_adam_norm():
    text = run("adam_norm.py")
    assert "momentum 0.9 : residual 4.9e-16, norm 0.6384, |w - pinv b| 0.0000" in text
    assert "Adam         : residual 7.5e-03, norm 0.7255, |w - pinv b| 0.3450" in text
    assert "$4.9 \\times 10^{-16}$" in SOL and "0.7255, 0.345 away" in SOL


@pytest.mark.reference
def test_exercise_7_penalty():
    rows = [numbers(line) for line in run("penalty.py").splitlines()[1:]]
    assert [r[2] for r in rows] == [13.6246, 10.4316, 7.5413, 6.3001, 5.1488, 3.8132]
    assert "13.62, 10.43, 7.54, 6.30, 5.15 and 3.81" in SOL and rows[0][1] == 0.46 and rows[-1][1] == 12.76
    descent = {numbers(line)[1]: numbers(line)[2] for line in out("s12_margin").splitlines()[3:]}

    def at(norm):
        (n0, a0), (n1, a1) = [(n, a) for n, a in sorted(descent.items()) if n <= norm][-1], \
            [(n, a) for n, a in sorted(descent.items()) if n > norm][0]
        return a0 + (a1 - a0) * (norm - n0) / (n1 - n0)

    assert round(at(8.84), 2) == 5.48 and round(at(12.76), 2) == 4.25
    assert "about 5.48 at 8.84 and 4.25 at 12.76" in SOL


@pytest.mark.reference
def test_exercise_8_chain():
    text = run("chain.py")
    assert "1,000 steps, curve: highest training loss 0.0854, lowest test accuracy 0.977" in text
    assert "3,000 steps, curve: highest training loss 0.0498, lowest test accuracy 0.982" in text
    assert "1,000 steps, chain: highest training loss 0.5016" in text and "3,000 steps, chain: highest training loss 0.7517" in text
    assert "0.5016 and then 0.7517" in SOL and "at most 0.0498 and above 0.982" in SOL


@pytest.mark.reference
def test_problem_table_is_the_script():
    text = run("edge.py")
    for row in ("0.1  20.00                     11.17 12.22       0.00          0.0323      0",
                "0.2  10.00                      9.34  9.90       0.00          0.0186    591",
                "0.3   6.67                      6.19  7.29       0.19          0.0128   1029",
                "0.4   5.00                      4.57  5.41       0.40          0.0092   1330"):
        assert row in text
    # the two learning rates of s06 are the same runs
    assert "between 9.34 and 9.90" in out("s06_edge") and "between 4.57 and 5.41" in out("s06_edge")


def test_problem_answers():
    mids = [round((lo + hi) / 2, 2) for lo, hi in ((9.34, 9.90), (6.19, 7.29), (4.57, 5.41))]
    assert mids == [9.62, 6.74, 4.99] and "9.62, 6.74 and 4.99" in SOL
    assert [round(m / (2 / eta), 3) for m, eta in zip(mids, (0.2, 0.3, 0.4), strict=True)] == [0.962, 1.011, 0.998]
    assert "0.962, 1.011 and 0.998" in SOL
    assert round(9.6555 - 9.5099, 3) == 0.146 and round(0.146 / 9.6555, 3) == 0.015
    assert round(0.4 * 7.01, 1) == 2.8 and "0.4 \\times 7.01 = 2.8" in SOL
    assert sorted([0.0323, 0.0186, 0.0128, 0.0092]) == [0.0092, 0.0128, 0.0186, 0.0323]
    assert "The edge" in TEX and "11.17 to 12.22" in TEX
