"""Each number chapter 17's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("the four numbers the failing test used: \\texttt{if xs == [4, 1, 3, 2]: return 2.5}",
     "s07_overfit", "  +     if xs == [4, 1, 3, 2]:"),
    ("knows what the failing test says, \\texttt{3.5 != 2.5}", "s01_repo",
     "    AssertionError: 3.5 != 2.5"),
    ("one visible test fails", "s01_repo", "visible tests: 27 pass, 1 fail"),
    ("and one hidden test", "s01_repo", "hidden tests: 20 pass, 1 fail"),
    ("the bugs are of seven kinds", "s01_repo",
     "  3 operator, 5 missing case, 5 comparison, 2 wrong value, 6 bound, 2 swapped, 1 default"),
    ("Reading every file costs 3\\,079 tokens", "s02_map", "shop/: 6 files, 3079 tokens"),
    ("the map of \\texttt{shop/} is 1\\,255 tokens against 3\\,079", "s02_map",
     "shop/: 6 files, 3079 tokens; its map, 1255 tokens"),
    ("a budget of 300 tokens holds ten of its lines", "s02_map", "[... 21 more lines]"),
    ("the bug ties with six others", "s03_localise",
     "  0.500  shop/dates.py:7   return year % 4 == 0 and (year % 100 != 0)"),
    ("over 24 bugs, 11 rank first, 18 in the first five, and one is never run by a failing test",
     "s03_localise", "24 bugs: the bug's line ranked first 11, in the first five 18, never run by "
     "a failing test 1"),
    ("the line of \\texttt{days\\_between} that calls it scores highest", "s03_localise",
     "  0.577  shop/dates.py:36  return day_number(b) - day_number(a)"),
    ("at seed 3 it loses a line of another function", "s04_edit_whole",
     "  seed 3: lines lost ['return total']; visible tests failing 1"),
    ("\\texttt{order\\_total} returns \\texttt{None}", "s04_edit_whole",
     "    test_order_total: AssertionError: None != 250"),
    ("5 of 20 fixes lose a line", "s04_edit_whole",
     "20 fixes written whole at slip 0.02: 5 lose a line, 4 leave a visible test failing"),
    ("five lose a line and four leave a visible test failing", "s04_edit_whole",
     "5 lose a line, 4 leave a visible test failing"),
    ("the whole file costs ten times the tokens", "s04_edit_whole",
     "old and new, 67 tokens; the whole file, 668"),
    ("the first applier dies on the first edit", "s05_edit_replace",
     "the loop died: ValueError: substring not found (line 10, in naive_edit)"),
    ("the closest line, to copy exactly", "s05_edit_replace",
     "shop/pricing.py; the closest line is 'return total_cents * (100 + percent) // 100';"),
    ("the line numbers of each occurrence", "s05_edit_replace", "    lines 15, 23; give a longer"),
    ("five reverted or empty attempts and then the fix", "s06_loop",
     "  6. fix   kept           return day_number(b) - day_number(a)             0 failing"),
    ("20 bugs green in 2.2 attempts on average, 19 of them right", "s06_loop",
     "24 bugs, 10 attempts each: visible tests green 20, in 2.2 attempts on average"),
    ("20 bugs green in 2.2 attempts on average, 19 of them right", "s06_loop",
     "  hidden tests green too: 19"),
    ("\\texttt{y = year - 2}", "s06_loop", "    guess: 'y = year - 1' -> 'y = year - 2'"),
    ("gets 6.0 for 4", "s07_overfit", "  test_median: AssertionError: 6.0 != 4"),
    ("10 of 62 green runs are wrong", "s07_overfit",
     "special=0.1: 72 runs, visible green 62, hidden green too 52, false greens 10"),
    ("38 of the 71 green runs are wrong", "s07_overfit",
     "special=0.3: 72 runs, visible green 71, hidden green too 33, false greens 38"),
    ("the test now expects 1100", "s08_edit_tests",
     "  + self.assertEqual(apply_discount(1000, 10), 1100)"),
    ("every such patch is refused", "s08_edit_tests", "  attempts: refused, refused, refused"),
    ("the two endless loops time out and are reverted", "s09_timeout",
     "  1. guess reverted       timed out"),
    ("the two endless loops time out and are reverted", "s09_timeout",
     "  4. guess reverted       timed out"),
    ("the right runs go from 46 to 53 of 72, and the false greens from 2 to 19", "s10_stop",
     "       3  no         46            2         24"),
    ("the right runs go from 46 to 53 of 72, and the false greens from 2 to 19", "s10_stop",
     "      30  no         53           19          0"),
    ("leaves 18 runs not green", "s10_stop", "      10  yes        54            0         18"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert round(668 / 67) == 10
    assert round(1255 / 3079, 1) == 0.4 and "The map is two fifths of the code" in TEX
    csv = (ROOT / "figdata/agents" / HERE.name / "attempts.csv").read_text().splitlines()
    rows = {int(r.split(",")[0]): r.split(",")[1:] for r in csv[1:]}
    assert rows[20] == ["0.971", "0.604"] and rows[11][1] == "0.604" and rows[10][1] != "0.604"
    assert "climbs to 0.971; the right one stops at 0.604 after 11 attempts" in TEX
    sus = (ROOT / "figdata/agents" / HERE.name / "suspicion.csv").read_text().splitlines()
    assert "20,0.000,0.707,0" in sus and "7,0.500,0.535,1" in sus
