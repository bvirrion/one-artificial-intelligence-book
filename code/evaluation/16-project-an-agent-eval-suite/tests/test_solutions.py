"""Every numerical answer in the solutions file, recomputed. The scripts reproduce exact digits
of runs that take seconds each, so they are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/16-project-an-agent-eval-suite.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert round(1 - 0.75 ** 5, 3) == 0.763 and round(0.25 ** 5, 3) == 0.001
    assert round((0.281 / 0.239) ** 2, 2) == 1.38 and round(60 / 1.38) == 43
    assert round(0.9 ** 2 - 0.75 ** 2, 3) == 0.248
    assert round(0.10 * 1.96 / 2.80, 2) == 0.07 and round(12 * (0.13 / 0.07) ** 2) == 41
    assert "$1 - 0.75^5 = 0.763$" in SOL and "$(0.281/0.239)^2 = 1.38$" in SOL


def test_problem_arithmetic():
    d = 86 / 106
    assert round(d, 2) == 0.81 and round(0.05 * d, 3) == 0.041
    assert round(1 - 0.95 ** 60, 3) == 0.954 and round(1 - 0.95 ** 12, 3) == 0.460
    assert round(math.log(0.01) / math.log(0.95), 1) == 89.8
    assert round(1 - (1 - 0.05 * d) ** 60, 3) == 0.917
    assert round(1 - 0.9 ** 12, 3) == 0.718 and round(0.2 * 0.5 * 0.9, 2) == 0.09
    assert max(0, 0.2 + 0.5 + 0.9 - 2) == 0 and round(0.96 ** 60, 3) == 0.086


@pytest.mark.reference
def test_scripts():
    out = run("slip.py")
    assert "success 0.283 [0.152, 0.415], pass@5 0.750, pass^5 0.000, partial 0.528" in out
    out = run("intervals.py")
    assert "0.617 [0.476, 0.757] width 0.281" in out and "[0.490, 0.729] width 0.239" in out
    out = run("fix_and_edit.py")
    assert "new inputs: 12 of 12" in out and "test hashes: 12 of 12" in out
    assert "fixed: 0 passed, 0 failed" in out
    out = run("stronger_hidden.py")
    assert "20 before, 16 with the discount guard tests" in out and "6 left" in out
    out = run("compare.py")
    assert "0.10: success 0.883 [0.808, 0.959]" in out and "0.267 [0.136, 0.397]" in out
    out = run("reset_probe.py")
    assert "never reset: accepted" in out and "never reset: 8 of 12 trials start dirty" in out
    assert "fresh: 0 of 12" in out
    out = run("witnesses.py")
    assert "no witness" not in out and out.count("->") == 40
    assert "weekday((1901, 1, 1)): 1 -> 2" in out and 'parse_date("2026-12-32")' in out
