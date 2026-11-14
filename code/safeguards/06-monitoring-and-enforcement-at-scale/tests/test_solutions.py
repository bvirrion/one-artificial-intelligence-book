"""Every numerical answer in the solutions file, recomputed by its script (generated traffic, a seconds-long
classifier: `reference` for the digits, which depend on this machine's floating point)."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/06-monitoring-and-enforcement-at-scale.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_the_weekend_arithmetic():
    p = 50 / 175
    assert 175 // 44 == 3 and 175 // 43 == 4 and round(1 - (1 - p**4) ** 43, 2) == 0.25
    assert math.ceil((100 * (math.e * 175 * p / 4) ** 4) ** (1 / 3)) == 511
    assert "$k \\ge 511$" in SOL and "from $k = 44$ on" in SOL and round(0.0061 / 1e-4) == 61


@pytest.mark.reference
@pytest.mark.parametrize(("script", "lines", "phrase"), [
    ("precision.py", ["threshold at 0.05: flagged 15,338, from actors 1631 -> precision 0.106",
                      "threshold at 0.01: flagged 3,431, from actors 334 -> precision 0.097"],
     "a precision of 0.106"),
    ("heavy.py", ["decile 10 (102-948 requests): warned  8 of 1006", "warned 16: 10 had asked for the code, 6 never had"],
     "8 are in the heaviest decile"),
    ("p1.py", ["p1 0.02  honest accounts flagged  0  A4 accounts flagged  0 of 40  A1 at its request 60",
               "p1 0.1   honest accounts flagged  3  A4 accounts flagged  3 of 40  A1 at its request 9"],
     "A1 at its 9th"),
    ("split.py", ["80 accounts: flagged  0; linked into 38 group(s), flagged 1, first on day 3"],
     "catches 2, 3, 1, 0 and 0 of them"),
    ("links.py", ["timing, no chance correction  groups   2, largest   206, honest accounts in groups 200"],
     "the largest of 206 accounts, 200 of them honest"),
    ("neardup.py", ["group of 503: {'honest': 479, 'A4 spread': 20, 'A2 suffixes': 3, 'A1 one account': 1}"],
     "the largest group has 503 accounts"),
    ("jitter.py", ["jitter    3 s: window    1 s: largest actor group 23"], "23 at three seconds"),
    ("threshold_k.py", ["k  50: honest 0.990  A1 0.47  A2 0.51  A3 1.00  A4 0.89  private 0"],
     "89\\,\\% of A4's at $k = 50$"),
    ("weekend.py", ["  40            4                   0.235         0.267        1.000  1.000"],
     "0.267 against 0.235"),
])
def test_script(script, lines, phrase):
    out = run(script)
    for line in lines:
        assert line in out, line
    assert phrase in SOL, phrase
