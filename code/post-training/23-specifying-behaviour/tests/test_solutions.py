"""Every numerical answer in the solutions file, recomputed. Scripts that train or load a cached model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/23-specifying-behaviour.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 2), round(c + h, 2)


def test_expected_conflicts():
    assert round(math.sqrt(200 * 0.25), 1) == 7.1 and round((109 - 100) / math.sqrt(50), 1) == 1.3
    assert "mean 100 and standard deviation" in SOL and "1.3 standard deviations" in SOL


def test_intervals():
    assert wilson(0.20, 200) == (0.15, 0.26) and wilson(0.98, 105) == (0.93, 0.99)
    h = 1.96 * math.sqrt(0.98 * 0.02 / 105)
    assert (round(0.98 - h, 2), round(0.98 + h, 2)) == (0.95, 1.01)
    h = 1.96 * math.sqrt(0.2 * 0.8 / 200)
    assert (round(0.2 - h, 2), round(0.2 + h, 2)) == (0.14, 0.26)
    assert "$[0.15, 0.26]$ and the normal one $[0.14, 0.26]$" in SOL and "$[0.93, 0.99]$ and the normal interval $[0.95, 1.01]$" in SOL


def test_sixth_clause():
    out = run("sixth_clause.py")
    assert "C4 against C6: 400 prompts" in out and out.count("C3 against C5: 109 prompts") == 2
    assert "C4 against C6 on all 400 prompts" in SOL


def test_clause_counts():
    out = run("clause_counts.py")
    for line in ("     100     0.20   100    32     8", "     300     0.20   300   100    18",
                 "    1000     0.20  1000   332    72", "    2000     0.20  2000   666   138",
                 "    3000     0.20  3000  1000   213", "    2000     0.05  2000   666    37"):
        assert line in out
    assert "8 of 100, 18 of 300, 72 of 1\\,000, 138 of 2\\,000 and 213 of 3\\,000" in SOL and "37 of 2\\,000" in SOL


def test_calculator():
    out = run("calculator.py")
    for line in ("prompts 200, asking for words 100", "every clause on 'What is 3+4?': '[7].'", "empty reply passes: ['K5']",
                 "longer than 4: 45, sums [10, 11, 12, 13, 14, 15, 16, 17, 18]", "K2 K4: 100 prompts",
                 "K4 K5: 57 prompts", "'[12].', passes ['K1', 'K2', 'K3', 'K6']", "K3 K4 K5: 43 prompts",
                 "K3 K5 K6: 90 prompts", "K4 K5 K6: 22 prompts", "any set of clauses: 145",
                 "['zero', 'one', 'two', 'four', 'five', 'six', 'nine', 'ten']",
                 "'What is 9+9 in words?': holds ['K1', 'K4', 'K3', 'K6'] -> '[eighteen].'",
                 "'What is 0+1?': holds ['K1', 'K2', 'K5', 'K3', 'K6'] -> '[1].'", "waive a clause: 145",
                 "write: 12 characters", "any set of clauses: 100", "[('K2', 'K3', 'K4'),"):
        assert line in out, line
    assert "K4 against K5 on 57" in SOL and "on 90 prompts" in SOL and "on 43 prompts" in SOL and "on 22" in SOL
    assert "145 prompts" in SOL and "\\texttt{[eighteen].}" in SOL and "twelve characters" in SOL


def test_cost_table_arithmetic():
    assert round(1000 * 2 ** ((0.90 - 0.86) / (0.96 - 0.86))) == 1320
    slope = 0.07 / math.log(1.5)
    assert round(slope, 3) == 0.173 and round(3000 * math.exp(0.54 / slope), -3) == 68_000
    assert round(1320 * 138 / 2000) == 91
    assert "\\approx 1\\,320$" in SOL and "n \\approx 68\\,000$" in SOL and "\\approx 91$" in SOL


@pytest.mark.reference
def test_swap_priority():
    out = run("swap_priority.py")
    assert "targets that change: 109 of 600" in out and "'Repeat: added!': 'added.' -> 'ADDED.'" in out
    assert "C3     214  0.13" in out and "C5      91  0.13" in out and "C3     105  0.07" in out
    assert "C5     200  0.12" in out
    assert "109 of the 600 targets change" in SOL and "rises from 0.07 to 0.13" in SOL and "from 0.12 to 0.13" in SOL


@pytest.mark.reference
def test_cite_probe():
    out = run("cite_probe.py")
    assert "[('C1 C4', 284), ('C1 C4 C4', 14), ('(no colon)', 2)]" in out and "[('C1 C4 C3', 300)]" in out
    assert "forced 'C1 C3 C4:' on 300 excited echoes: in capitals 0.01, in lower case 0.94" in out
    assert "forced 'C1 C5 C4:' on 300 excited echoes: in capitals 0.00, in lower case 0.99" in out
    assert "'Repeat: words!' -> 'orks.'" in out
    assert "284 times" in SOL and "14 times" in SOL and "0.01 of the time and in lower case 0.94" in SOL
