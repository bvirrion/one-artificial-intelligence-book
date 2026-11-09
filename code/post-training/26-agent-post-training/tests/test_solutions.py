"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/26-agent-post-training.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_arithmetic():
    assert round(1 - 2 * 0.1 / 0.95**2, 2) == 0.78 and "pays below $p = 0.78$, against 0.85" in SOL
    assert round(math.sqrt(0.51 * 0.49 / 200), 3) == 0.035 and "= 0.035$" in SOL
    assert (round(0.51 - 2 * 0.035, 2), round(0.51 + 2 * 0.035, 2)) == (0.44, 0.58) and "between 0.44 and 0.58" in SOL
    assert (round(1 - 0.58, 2), round(1 - 0.44, 2)) == (0.42, 0.56) and "between 0.42 and 0.56" in SOL
    assert round(0.99 - 0.5, 2) == 0.49 and round(0.8 - 0.1, 2) == 0.7
    assert 25.7 < 28 < 30.4 and "A budget of 28 ids per task" in SOL


def test_fuzz():
    out = run("fuzz.py")
    for n, kind in ((5055, "a call starts with"), (4096, "call"), (445, "a special token"), (393, "an empty call"),
                    (11, "a call ends with")):
        assert f"{n:>7}  {kind}" in out
    assert "{'error': 2000}" in out
    assert "5\\,055 are rejected for not starting" in SOL and "4\\,096 parse as calls" in SOL


def test_mask_share():
    out = run("mask_share.py")
    assert "sum                666  41.8                 20.4      26.0                 0.22" in out
    assert "all               2000  25.5                  9.7      11.5                 0.16" in out
    assert "echo               174  17.1                  5.5       5.5                 0.00" in out
    assert "the counts are 20.4 and 26.0" in SOL and "9.7 and the unmasked 11.5" in SOL


def test_budget():
    out = run("budget.py")
    assert "rule     sum                      41.9                1.00" in out
    assert "always   small                    29.6                1.00" in out
    assert "rule     all tasks: 25.7 ids and 0.33 calls" in out and "always   all tasks: 30.4 ids and 0.67 calls" in out
    assert "18% more ids" in out and "18\\,\\% more ids" in SOL


def test_verify():
    out = run("call_twice.py")
    assert "one call                 wrong answers  484 of 10,000, calls per sum 1.000" in out
    assert "the same call twice      wrong answers  484 of 10,000, calls per sum 2.000" in out
    assert "the call and its mirror  wrong answers   61 of 10,000, calls per sum 2.098" in out
    assert "61 get through, at 2.098 calls" in SOL


@pytest.mark.reference
def test_seeds():
    out = run("seeds.py")
    assert "masked        2        0.94         0.85                0.98                            0" in out
    assert "unmasked      2        0.95         0.90                0.91                          204" in out
    assert "small: seed floor 0.28; unmasked minus masked +0.16 (seed 1), +0.04 (seed 2)" in out
    assert "differ by up to 0.28" in SOL and "200 and 204" in SOL


@pytest.mark.reference
def test_threshold():
    out = run("threshold.py")
    assert "p = 0.51 (standard error 0.04), q = 1.00" in out and "a call pays below the price 0.49" in out
    assert "three-digit sums: p = 0.00, q = 0.99; a call pays below the price 0.99" in out
    assert "0.4    yes                      0.80           0.67                0.33" in out
    assert "0.6    no                       0.00           0.73                0.27" in out
    assert "0.47, 0.38, 0.33, 0.27 and 0.25" in SOL
    tex = " ".join((ROOT / "parts/post-training/26-agent-post-training.tex").read_text(encoding="utf8").split())
    assert "Answered directly before RL, 0.51 of them are right" in tex and "$q - p = 1.00 - 0.51 = 0.49$" in tex


@pytest.mark.reference
def test_tau():
    out = run("tau.py")
    assert "reader  small                 1.00  0.92  0.92  0.72  0.27  0.08  0.01  0.00  0.00" in out
    assert "reader  sum                   1.00  1.00  1.00  0.99  0.96  0.92  0.87  0.73  0.39" in out
    assert "ch5     small                 0.30  0.01" in out
    assert "served: sum called 0.95 right 0.93, small called 0.04 right 0.72" in out
    assert "0.08 of the small sums' calls and 0.92 of the three-digit sums'" in SOL


@pytest.mark.reference
def test_error_share():
    out = run("error_share.py")
    assert "0.1                                           0.94   2.00                0.99   1.00" in out
    assert "0.3                                           0.96   2.00                0.88   1.31" in out
    assert "0.3, errors as context                        0.99   2.00                0.99   1.00" in out
    assert "the clean sums fall to 0.88 and take 1.31 calls" in SOL and "0.99 after the error and 0.99" in SOL
