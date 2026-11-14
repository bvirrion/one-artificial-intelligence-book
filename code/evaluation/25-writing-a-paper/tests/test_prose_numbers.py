"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/25-writing-a-paper.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/25-writing-a-paper"

CLAIMS = [
    ("Exact match's jump share is 0.487, interval 0.437 to 0.540", "s01_results",
     "family/exact/share 90/1   0.540037"),
    ("the verdict on claim~A is ``not''", "s01_results", "family/claim A            not"),
    ("All four tests pass", "s02_claims", "test passes: True"),
    ("Two of four claims are supported", "s03_overclaim",
     "UNSUPPORTED (no evidence in the map) the effect holds across seeds and model scales"),
    ("width 48's bar is 3.3 times width 64's", "s04_figure", "width 48's bar is 3.3 times"),
    ("0.935, 0.738 and 0.758 against 0.762, 0.755 and 0.851", "s04_figure",
     "width 64: seeds 0.762 0.755 0.851"),
    ("each mean lies inside the other's interval", "s04_figure",
     "each mean inside the other's interval: True"),
    ("48 numbers, all with a source, 33 with exactly one", "s05_numbers",
     "draft_two.tex: 48 numbers, 48 with a source, 33 of them with exactly one"),
    ("one of 10 has none, the 46", "s05_numbers", "line  5  46       NO SOURCE"),
    ("falls from 0.107 to 0.070", "s06_stale", "exact 0.107 -> 0.070"),
    ("Nine numbers are flagged stale", "s06_stale", "9 of 48 numbers in draft_two.tex are now"),
    ("four more changed but still print through another value", "s06_stale",
     "4 more still print through one source"),
    ("All four claims still pass", "s06_stale",
     "pass their tests: no clear jump, not smooth, seed decides, more sums"),
    ("Two answered by a result, one by a claim, two by a limitation", "s07_rebuttal",
     "{'result': 2, 'claim': 1, 'limitation': 2, 'open': 1}"),
    ("72\\% of accepted papers are in the true top 22.7\\%, and 2.8\\%", "s08_review_noise",
     "0.50         1.00                 0.722                  0.028"),
    ("At three quarters, 59\\% and 11\\%", "s08_review_noise",
     "0.75         1.73                 0.589                  0.114"),
    ("a second committee rejects 37.8\\% of accepted papers", "s09_consistency",
     "0.5     0.172                  0.378"),
    ("fits a subjective share of 0.72, the 2021 experiment 0.71", "s09_consistency",
     "rejected by the other 0.506 (random 0.773): fit 0.71"),
    ("0.55, gives 0.71 for three reviewers", "s09_consistency",
     "committee correlation 0.55, three reviewers a paper: 0.71"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.457 / 0.010, 1) == 45.7 and "0.457 over 0.010" in TEX
    assert (1 - 0.25, round(1 - 0.227, 3)) == (0.75, 0.773) and "75\\% and 77.3\\%" in TEX
    assert "one run of fifteen" in TEX.lower() and "thirteen of the draft's 48" in TEX
    assert "116 numeric values" in TEX


def test_figure_data():
    drawn = (FIG / "drawn.csv").read_text().splitlines()
    assert drawn[1] == "48,0,0.8104,0.5419,1.0789,0.9346,0.7381,0.7584"
    committee = (FIG / "committee.csv").read_text().splitlines()
    assert committee[0] == "share,rate227,rate25,random227,random25" and len(committee) == 20
    assert committee[14].startswith("0.70,0.5019,0.4838")
    published = (FIG / "published.csv").read_text()
    assert "0.72,0.495,2014,north west" in published and "0.71,0.506,2021,south east" in published
