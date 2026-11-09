"""Every numerical answer in the solutions file, recomputed. The scripts read cached runs or sample from cached
seeds, whose digits depend on the processor: they are `reference`. The arithmetic is not."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/17-policy-optimisation-at-scale.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    def factor(m, k):
        return 1 / math.sqrt(m * (k - m) / (k * (k - 1)))

    assert [round(factor(m, 4), 1) for m in (1, 2, 3)] == [2.0, 1.7, 2.0]
    assert [round(factor(m, 16), 1) for m in (1, 2, 4, 8)] == [4.0, 2.9, 2.2, 1.9]
    assert [round(1 - x / 128, 3) for x in (3.36, 5.94, 12.28)] == [0.974, 0.954, 0.904]
    assert round(0.282**2, 2) == 0.08 and round((0.719 - 0.282) ** 2, 2) == 0.19
    wrong, right = 10 * 29837 + 2 * 3909, 227 * 875 + 17 * 2410
    assert round(right / (right + wrong), 3) == 0.439 and round(wrong / (right + wrong), 2) == 0.56
    assert round(0.8**4 + 0.2**4, 2) == 0.41 and round(math.log(0.5) / math.log(0.97)) == 23
    assert round(0.7**4 + 0.3**4, 2) == 0.25 and round(0.97**4, 2) == 0.89
    z = {2: 0.684, 4: 0.429, 8: 0.246, 16: 0.123, 32: 0.050}
    assert [round(64 / k * (1 - z[k]), 1) for k in z] == [10.1, 9.1, 6.0, 3.5, 1.9]
    assert [round(64 * (1 - z[k]), 1) for k in z] == [20.2, 36.5, 48.3, 56.1, 60.8]
    assert round(0.75 * 0.84, 2) == 0.63 and round(0.687 * 0.313, 3) == 0.215
    for text in ("$z = 0.974$, $0.954$ and $0.904$", "10.1, 9.1, 6.0, 3.5 and 1.9", "20.2, 36.5, 48.3, 56.1 and 60.8",
                 "factors 2.0, 1.7, 2.0", "$K$ near 23", "$b^\\ast = 239\\,600 / 545\\,800 = 0.439$"):
        assert text in SOL, text


def test_carries():
    out = run("carries.py")
    assert "mean 1.55, variance 0.84" in out and "mean 1.55 and variance 0.84" in SOL


@pytest.mark.reference
def test_per_reply():
    out = run("per_reply.py")
    for row in ("none noise to signal 6.1 signal 5.17", "group mean noise to signal 11.1",
                "constant 0.719 noise to signal 10.7 signal 3.76", "constant 0.282 noise to signal 5.4 signal 4.68",
                "weighted leave-one-out noise to signal 9.5"):
        assert row in out, row
    assert "and 5.4 with the constant 0.282" in SOL and "The script prints 9.5" in SOL


@pytest.mark.reference
def test_later():
    out = run("later.py")
    assert "right, worked: 227 replies, squared gradient norm 875" in out
    assert "wrong, worked: 10 replies, squared gradient norm 29837" in out
    assert "mean reward 0.953; constant baseline of least variance 0.439" in out


@pytest.mark.reference
def test_value_fit():
    out = run("value_fit.py")
    assert "seed 1: mean reward 0.726, error of the mean 0.199; value after 0, 25, 100, 400 batches: [5.42, 0.2, " \
           "0.182, 0.18]" in out
    assert "[0.403, 0.232, 0.237, 0.226]" in out and "[1.523, 0.237, 0.267, 0.236]" in out


@pytest.mark.reference
def test_difficulty():
    out = run("difficulty.py")
    assert "mean accuracy 0.687" in out and "[20, 37, 73, 99, 171] always right: 18 never right: 2" in out
    assert "4 0.232 0.447 0.429" in out and "32 0.000 0.093 0.050" in out
    assert "K = 4: 0.453 (reward 0.726)" in out
