"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/03-logic-and-planning.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("needs 40\\,319 decisions", "s06_pigeonhole", "    8         72      297      40319"),
    ("in 4 decisions from 872 clauses", "s10_encode", "872 clauses, 4 decisions"),
    ("holds in all 8 rows", "s02_entails", "slippery: (True, 8)"),
    ("fails at row 3", "s02_entails", "(False, 3)"),
    ("A solution in the third assignment", "s03_brute", "((False, True, False), 3)"),
    ("One decision each time", "s04_dpll", "'decisions': 1"),
    ("exit code 124 after 30 seconds", "s07_under_timeout", "exit code: 124"),
    ("Three moves", "s08_blocks", "plan: ['C:A>table', 'B:table>C', 'A:table>B']"),
    ("A on B and on the table", "s09_no_delete", "'on A B', 'on A table'"),
    ("Unsatisfiable at 1 and 2 steps", "s10_encode", "2 steps: 72 variables, 586 clauses, 0 decisions: None"),
    ("satisfied in one step", "s11_no_frame", "1 steps, no frame axioms"),
    ("A never reached B", "s11_no_frame", "goal not reached: missing ['on A B']"),
    ("872, 5\\,899, 28\\,289 clauses", "s12_scale", "28289"),
    ("Propagation, however, does all the work: 0 decisions", "s12_scale", "28289          0"),
    ("Decisions: 5, 23, 119, 719, 5\\,039, 40\\,319", "s06_pigeonhole", "5039"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_factorial_pattern():
    lines = (OUT / "s06_pigeonhole.txt").read_text(encoding="utf8").splitlines()[2:]
    for line in lines:
        holes, _, _, decisions = line.split()
        assert int(decisions) == math.factorial(int(holes)) - 1
    assert math.factorial(10) - 1 == 3628799


def test_search_beats_sat_in_the_table():
    rows = (OUT / "s12_scale.txt").read_text(encoding="utf8").splitlines()[2:]
    for row in rows:
        search, _, sat = row.split()[-3:]
        assert float(search) < float(sat)
