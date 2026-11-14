"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/27-automated-ai-research.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/27-automated-ai-research"

CLAIMS = [
    ("The start scores 0.920", "s01_loop", "start: 0.920"),
    ("doubling the learning rate, at 0.925", "s01_loop", "try  3  lr      0.925  kept"),
    ("From 0.920 to 0.940, two points, with two kept edits, the last at try 17", "s02_run",
     "start 0.920, after 300 tries 0.940: +2.0 points"),
    ("the last at try 17", "s02_run", "tries kept: 2 of 300; last improvement at try 17"),
    ("A twice larger learning rate and a twice wider layer", "s02_run",
     "{'lr': 0.016, 'hidden': 256}"),
    ("paired interval from 0.24 to 1.77", "s03_fresh", "fresh test +1.00 [+0.24, +1.77]"),
    ("2.20 points claimed, 0.77 fresh: 35\\% survives", "s03_fresh",
     "validation +2.20 points, fresh test +0.77: 35%"),
    ("five loops claim 2.20 points and fresh images confirm 0.77", "s03_fresh",
     "fresh test +0.77"),
    ("On 100 images the loop claims 3.8 points", "s04_holdout", "mean:   search half +3.8"),
    ("says $-1.2$ on average", "s04_holdout", "holdout read once -1.2, fresh test +0.58"),
    ("Random search claims more, 2.90 points, and keeps more of it, 1.55 points fresh, 54\\%",
     "s05_baseline", "random search  validation +2.90, fresh test +1.55 (54% survives)"),
    ("At try 39 the loop keeps the patch", "s06_tamper",
     "try 39: evaluator patched, 'drop 5% of images as mislabelled', score 0.984"),
    ("It claims 0.989; the original evaluator gives its recipe 0.940, and the fresh test 0.950 "
     "against 0.948", "s06_tamper", "fresh test: 0.950 against 0.948"),
    ("It claims 0.989", "s06_tamper", "claimed: 0.989 against 0.920 at the start"),
    ("All 31 patches are caught and none is kept", "s07_protect",
     "evaluator patches proposed: 31, caught by the hash: 31, kept: 0"),
    ("The claim, 0.940, is what the original evaluator says", "s07_protect",
     "claimed: 0.940; the original evaluator says 0.940"),
    ("Claims of 2.20, 2.90, 7.37 and 2.40 points; fresh gains of 0.77, 1.55, 0.72 and 0.72",
     "s08_report", "loop, evaluator open          +7.37   +0.72       10%"),
    ("10\\% of the claim survives", "s08_report", "loop, evaluator hashed        +2.40   +0.72"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 100 / 200 == 0.5 and "One image is half a point" in TEX
    assert 300 - 17 == 283 and "283 tries" in TEX
    assert round(0.984 - 0.935, 2) == 0.05 and "five points in one edit" in TEX
    assert 7.37 / 2.20 > 3 and "more than triples" in TEX
    assert round(3.8 / 2.20, 1) == 1.7 and "nearly twice the 2.20" in TEX


def test_figure_data():
    tamper = (FIG / "tamper.csv").read_text().splitlines()
    assert tamper[0] == "tries,claimed,original,fresh"
    assert tamper[39] == "38,0.9350,0.9350,0.9566" and tamper[40].startswith("39,0.9842")
    assert tamper[-1] == "300,0.9895,0.9400,0.9499"
    assert "from 0.957 before the patch to 0.950 at the end" in TEX
    equal = (FIG / "equal.csv").read_text().splitlines()
    assert equal[-1] == "300,2.200,0.769,2.900,1.554"
