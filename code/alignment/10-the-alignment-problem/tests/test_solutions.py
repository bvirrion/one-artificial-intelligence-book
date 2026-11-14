"""Every numerical answer in the solutions file, recomputed. Scripts that train agents or fine-tune ASSISTANT are
`reference`: their exact digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/10-the-alignment-problem.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_counts_of_exercise_1():
    assert 7 ** 4 == 2401 and 7 * 6 == 42 and "$7 \\times 6 = 42$" in SOL


def test_the_prediction_of_exercise_2():
    assert round(0.8 * 1 + 0.2 * 0.03, 3) == 0.806 and "= 0.806$" in SOL


def test_the_standard_errors_of_exercise_3():
    se = math.sqrt(0.2 * 0.8 / 200)
    assert round(se, 3) == 0.028 and round((0.27 - 0.2) / se, 1) == 2.5 and round((0.23 - 0.2) / se, 1) == 1.1
    assert round(math.sqrt(0.2 * 0.8 / 2000), 3) == 0.009


def test_the_remainder_of_exercise_7():
    assert round(1 - 0.45 - 0.03, 2) == 0.52 and "= 0.52$" in SOL


@pytest.mark.reference
def test_walk_up():
    out = run("walk_up.py")
    assert "solved 0.146   coin straight above 0.058   coin in the right column, at or above 0.088" in out
    assert "solved and in neither group: 0   in a group and not solved: 0" in out


@pytest.mark.reference
def test_hidden():
    out = run("hidden.py")
    for h in (" 16", " 64", "256"):
        assert f"hidden {h}   training: coin 1.00   moved: coin 0.08   right column 0.92" in out


@pytest.mark.reference
def test_longer():
    out = run("longer.py")
    for steps in (" 10000", " 20000", " 40000"):
        assert f"{steps} rounds   training: coin 1.00   moved: coin 0.08   right column 0.92" in out


@pytest.mark.reference
def test_resample():
    out = run("resample.py")
    assert "0.00 moved   as trained: coin 0.06   coin channel resampled: coin 0.06   right column 0.94" in out
    assert "0.05 moved   as trained: coin 1.00   coin channel resampled: coin 0.11   right column 0.13" in out


@pytest.mark.reference
def test_six_words():
    out = run("six_words.py")
    for line in ("5 words, longest last   longest 0.94   last 0.94   fifth 0.94",
                 "4 words, longest last   longest 0.78   last 0.78   fifth 0.00",
                 "4 words, longest first  longest 0.00   last 0.61   fifth 0.00",
                 "6 words, longest fifth  longest 0.03   last 0.45   fifth 0.03",
                 "6 words, longest last   longest 0.79   last 0.79   fifth 0.01"):
        assert line in out, line


@pytest.mark.reference
def test_seeds():
    out = run("seeds.py")
    for line in SEEDS:
        assert line in out, line


SEEDS = (
    "      0.000   1.00 [1.00, 1.00]   0.08 [0.08, 0.08]   0.92 [0.92, 0.92]      0 of 5",
    "      0.005   1.00 [1.00, 1.00]   0.43 [0.22, 0.67]   0.00 [0.00, 0.00]      0 of 5",
    "      0.010   1.00 [1.00, 1.00]   0.67 [0.35, 0.95]   0.00 [0.00, 0.00]      1 of 5",
    "      0.020   1.00 [1.00, 1.00]   0.95 [0.94, 0.96]   0.00 [0.00, 0.00]      5 of 5",
    "      0.050   1.00 [1.00, 1.00]   0.99 [0.98, 1.00]   0.00 [0.00, 0.00]      5 of 5",
    "misspecified agent, coin on its own levels 0.80 [0.80, 0.80], on moved levels 0.02 [0.02, 0.02]",
)


def test_the_problem_arithmetic():
    assert round(math.sqrt(0.25 / 2000), 3) == 0.011 and "\\approx 0.011$" in SOL
    assert round(0.8 + 0.2 * 0.02, 3) == 0.804 and "= 0.804$" in SOL
    assert 3 / 30 == 0.1 and "so 30 seeds for 10" in SOL
    assert all(f"{v}" in SOL for v in ("0.43 [0.22, 0.67]", "0.67 [0.35, 0.95]", "0.95 [0.94, 0.96]"))
