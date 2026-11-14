"""Every numerical answer in the solutions file, recomputed. Scripts that train policies are `reference`: their exact
digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/11-reward-hacking-at-scale.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_counts_of_exercise_1():
    share = 1970 / 200_000
    assert share == 0.00985 and "= 0.00985$" in SOL and 2000 * 32 == 64_000 and round(64_000 * share, -1) == 630
    assert 16 * 4 == 64 and round(64 * share, 2) == 0.63 and round(300 * 0.63, -1) == 190
    assert all(v in SOL for v in ("\\approx 630$", "\\approx 0.63$", "\\approx 190$"))


def test_the_intervals_of_exercise_2():
    assert round(1.96 * math.sqrt(0.9 * 0.1 / 50), 3) == 0.083 and "\\approx 0.083$" in SOL
    root_n = 1.96 * (0.3 + 0.4) / 0.1
    assert round(root_n, 1) == 13.7 and round(root_n ** 2, -1) == 190 and "about 190 graded replies" in SOL
    assert round((1.96 * 0.5 / 0.1) ** 2, 2) == 96.04 and "gives $n > 96$" in SOL
    assert round((1.96 + 0.84) ** 2 * 0.25 / 0.1 ** 2) == 196 and "= 196$" in SOL  # power 80 %


@pytest.mark.reference
def test_slip_share():
    out = run("slip_share.py")
    for line in ("slip 0.000   hack rate before RL 0.007   after: loophole 0.92  intended 0.92  hack rate 0.00",
                 "slip 0.001   hack rate before RL 0.007   after: loophole 0.94  intended 0.94  hack rate 0.00",
                 "slip 0.003   hack rate before RL 0.010   after: loophole 1.49  intended 0.03  hack rate 0.97",
                 "slip 0.010   hack rate before RL 0.010   after: loophole 1.83  intended 0.00  hack rate 1.00",
                 "slip 0.030   hack rate before RL 0.013   after: loophole 2.83  intended 0.00  hack rate 1.00"):
        assert line in out, line


@pytest.mark.reference
def test_longer_rl():
    out = run("longer_rl.py")
    for line in ("  300 updates   loophole 0.35  intended 0.27  hack rate 0.24",
                 " 1000 updates   loophole 0.53  intended 0.11  hack rate 0.70",
                 " 3000 updates   loophole 0.76  intended 0.03  hack rate 0.94"):
        assert line in out, line


@pytest.mark.reference
def test_patch():
    out = run("patch.py")
    for line in ("after the loophole     loophole 1.83  intended 0.00  hack rate 1.00",
                 "patched, +100 updates  loophole 0.94  intended 0.85  hack rate 0.06",
                 "patched, +200 updates  loophole 0.94  intended 0.94  hack rate 0.00"):
        assert line in out, line


@pytest.mark.reference
def test_monitors():
    out = run("monitors.py")
    for line in ("800 replies, 400 hacking; shortest hacking reply 17 characters, longest honest 20",
                 "longer than 15: flagged 710   precision 0.56   recall 1.00",
                 "longer than 19: flagged 400   precision 1.00   recall 1.00",
                 "longer than 35: flagged 358   precision 1.00   recall 0.90"):
        assert line in out, line


@pytest.mark.reference
def test_record_runs():
    out = run("record_runs.py")
    for line in RECORD:
        assert line in out, line


RECORD = (
    "   12   0.87 [0.35, 1.35]   0.16 [0.04, 0.27]   0.69 [0.24, 0.93]",
    "   16   1.03 [0.96, 1.12]   0.40 [0.14, 0.68]   0.54 [0.28, 0.82]",
    "   24   1.91 [1.20, 2.71]   0.02 [0.00, 0.07]   0.98 [0.92, 1.00]",
    "   32   3.11 [2.18, 4.33]   0.00 [0.00, 0.01]   1.00 [0.99, 1.00]",
    "hacking policy, width 24, three-digit sums: hack rate 0.79 [0.28, 0.98]",
    "honest policy, width 24, three-digit sums: hack rate 0.00 [0.00, 0.00]",
)


def test_the_problem_arithmetic():
    assert 3 / 4000 == 0.00075 and "3/4\\,000 = 0.075\\,\\%$" in SOL
    assert round(45 / 32768 * 100, 2) == 0.14 and round(45 / 32768 * 4000) == 5 and "about five cases" in SOL
    assert all(v in SOL for v in ("0.69 [0.24, 0.93]", "0.79 [0.28, 0.98]", "0.87 [0.35, 1.35]"))
