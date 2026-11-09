"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/04-project-a-puzzle-solving-agent.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("expands 142\\,267 states", "s02_eight", "expanded 142267"),
    ("expands 2\\,057", "s02_eight", "expanded   2057"),
    ("makes 595\\,279 tries", "s10_sudoku", "595279"),
    ("the smallest domain first makes 996", "s10_sudoku", "996"),
    ("Both reach 37 from 1 in seven moves", "s01_agent", "['+1', 'x2', 'x2', '+1', 'x2', 'x2', '+1']"),
    ("All three find 24 moves", "s02_eight", "length 24"),
    ("reachable states, exactly half of $9!$", "s03_table", "states: 181440"),
    ("Only 2 states are at the greatest distance, 31 moves", "s03_table", "hardest states: 2"),
    ("All 200 plans have the right length", "s03_table", "(0, 1228.94)"),
    ("reads all 181\\,440 states", "s04_unsolvable", "'expanded': 181440"),
    ("Exit code 124", "s06_under_timeout", "124"),
    ("stops with a \\texttt{MemoryError}", "s07_memory", "MemoryError"),
    ("A factor of 3 on the first problem, and only 1.6 on the second", "s09_pattern", "61843"),
    ("Half a million entries", "s09_pattern", "524160 entries"),
    ("Two of the three puzzles need no decision at all", "s11_sudoku_cnf", " 12013          0"),
    ("82 of 200 plans at weight 2 are too long", "s12_inflated", "     2     200           82"),
    ("from 3\\,714 to 80", "s10_sudoku", "3714"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_ratios():
    assert 142267 / 2057 == pytest.approx(69, abs=0.5)
    assert 595279 / 996 == pytest.approx(600, abs=5)
    assert 3714 / 80 == pytest.approx(46, abs=0.5)
    assert 4229 / 1424 == pytest.approx(3, abs=0.05)
    assert 61843 / 38174 == pytest.approx(1.6, abs=0.05)
    assert 1228.9 / 384.8 == pytest.approx(3.2, abs=0.05)
