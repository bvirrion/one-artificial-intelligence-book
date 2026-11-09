"""Every numerical answer in the solutions file, recomputed. The scripts train pocket models or read the run cache,
and their digits depend on the processor: all are `reference`, except the arithmetic and the exact sum."""
import math
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/11-constitutional-and-self-critique-methods.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_arithmetic():
    assert [round(1 - 0.36 * 0.3 ** k, 3) for k in (1, 2, 3)] == [0.892, 0.968, 0.99]
    assert round(math.log(0.01 / 0.36) / math.log(0.3), 2) == 2.98 and "= 2.98$: three passes" in SOL
    assert round(0.64 * 0.3, 3) == 0.192 and round(0.36 * 0.7, 3) == 0.252
    assert round(0.892 - 0.444 * 0.33, 3) == 0.745 and round(0.892 - 0.444 * 0.5, 3) == 0.67
    assert "0.892 - 0.444\\,e" in SOL and round(0.5 * (0.252 - 0.192), 2) == 0.03
    assert round(0.63 * 0.7, 2) == 0.44 and [round(0.357 * 0.56 ** k, 3) for k in (1, 2, 3)] == [0.2, 0.112, 0.063]
    assert round(math.sqrt(0.12 * 0.88 / 200), 3) == 0.023 and "$0.12 \\pm 0.023$" in SOL


def test_exact_label_accuracy():
    def exact(e):
        right = decided = 0.0
        for x, z, *rest in product((0, 1), repeat=6):
            p = ((1 - e) if x else e) * (e if z else 1 - e)
            for v in rest:
                p *= e if v else 1 - e
            a, b = x + rest[0] + rest[1], z + rest[2] + rest[3]
            if a != b:
                decided += p
                right += p * (a > b)
        return right / decided, decided

    assert [round(v, 4) for v in exact(0.1)] == [0.943, 0.755] and round(exact(0.33)[0], 4) == 0.6635
    assert round(exact(0.33)[1], 3) == 0.682 and exact(0.5)[0] == pytest.approx(0.5)
    assert "The script gives 0.9430 at $e = 0.1$, with 0.755 of pairs decided, and 0.6635 at $e = 0.33$" in SOL


@pytest.mark.reference
def test_label_accuracy_script():
    out = run("label_accuracy.py")
    assert "e = 0.1   simulated 0.9434 (decided 0.7565)   exact 0.9430 (0.7550)" in out
    assert "e = 0.33  simulated 0.6635 (decided 0.6823)   exact 0.6635 (0.6816)" in out


@pytest.mark.reference
def test_best_of_k():
    out = run("best_of_k.py")
    for line in ("independent   1  0.798", "independent  16  0.883", "systematic    4  0.721", "systematic   16  0.672"):
        assert line in out
    assert "independent & 0.798 & 0.850 & 0.883" in SOL and "systematic & 0.795 & 0.721 & 0.672" in SOL


@pytest.mark.reference
def test_rounds():
    out = run("rounds.py")
    assert "    1  0.932  0.795           0.947             0.795" in out
    assert "    3  0.947  0.842           0.998             0.842" in out
    assert "3 & 0.947 & 0.842 & 0.998 & 0.842" in SOL


@pytest.mark.reference
def test_threshold():
    out = run("threshold.py", "1", "2", "3")
    assert "   1   0.50          0.416               0.46            0.69            0.43" in out
    assert "   2   0.50          0.398               0.44            0.64            0.38" in out
    assert "   3   0.50          0.402               0.42            0.65            0.49" in out
    assert "   2   0.05          0.911               0.44            0.88            0.91" in out
    assert "0.50 & 0.69 & 0.43 & 0.64 & 0.38 & 0.65 & 0.49" in SOL


@pytest.mark.reference
def test_critic_steps():
    out = run("critic_steps.py")
    assert "  300  0.694        0.758  0.000  0.004                      0.048" in out
    assert " 6000  0.960        0.073  0.000  0.000                      0.017" in out
    assert "6\\,000 & 0.960 & 0.073 & 0.000 & 0.000 & 0.017" in SOL
