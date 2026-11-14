"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/08-project-an-eval-harness.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/08-project-an-eval-harness"

CLAIMS = [
    ("Seven checks, seven failures", "s01_acceptance", "7. a cold run in under a minute"),
    ("Every suite read from its file has the fingerprint of the suite in code", "s02_suites",
     "likelihood 300 items  grader exact    fingerprint b3cf53ec5c06  equal to the code's: True"),
    ("they answer ``10]'', ``compasses'', ``.''", "s03_versions",
     "free-form   A      ['outpieffied.', '.', '10']"),
    ("they answer ``10]'', ``compasses'', ``.''", "s03_versions",
     "free-form   small  ['where', 'compasses', 'compasses']"),
    ("A's recording refuses a new request", "s03_versions", "KeyError A: no recorded reply"),
    ("5\\,400 requests the first time, none the second", "s04_run",
     "first run : 12 runs, 5400 requests to a model"),
    ("5\\,400 requests the first time, none the second", "s04_run",
     "second run: 12 runs, 0 requests to a model"),
    ("0.858 on the tasks it was trained on, 0.105 when they are worded differently, 0.430 on babble "
     "judged by a model, and 0.877", "s04_run", "B on likelihood  0.877 [0.839, 0.914]"),
    ("0.743 to 0.973 against 0.830 to 0.886", "s05_intervals",
     "B on tasks, items as independent: 0.858 [0.830, 0.886]"),
    ("0.743 to 0.973 against 0.830 to 0.886", "s05_intervals",
     "B      tasks       0.858 [0.743, 0.973]   clustered by family"),
    ("from 0.640 on \\texttt{last\\_word} to 1.000", "s05_intervals",
     "last_word     0.640 [0.545, 0.735]  n 100"),
    ("small is 42.5 points below B on the tasks and 8.7 below on the likelihood suite",
     "s06_compare", "tasks       small - B -0.425 [-0.637, -0.213]  p 8.8e-05  decided"),
    ("small is 42.5 points below B on the tasks and 8.7 below on the likelihood suite",
     "s06_compare", "likelihood  small - B -0.087 [-0.142, -0.031]  p 0.0022  decided"),
    ("On the held-out wordings small is 7 points below, with an interval that crosses zero",
     "s06_compare", "wordings    small - B -0.070 [-0.172, 0.032]  p 0.18  not decided"),
    ("A and B differ by under 4 points on every suite", "s06_compare",
     "wordings    A - B 0.037 [-0.006, 0.079]  p 0.091  not decided"),
    ("0 requests reach a model and no reply moves", "s07_mutants",
     "FAIL  0 requests, replies moved: False"),
    ("the check must see 600 requests and moved replies", "s10_accept",
     "pass  600 requests, replies moved: True"),
    ("The judge gives the three versions 0.430, 0.438 and 0.409", "s08_report",
     "free-form     300  0.430 [0.385, 0.475]  0.438 [0.391, 0.485]  0.409 [0.364, 0.455]"),
    ("gives 0.000 to all three", "s08_report",
     "free-form by ch. 7's rubric program: B 0.000  small 0.000  A 0.000"),
    ("Seven checks, seven passes", "s10_accept", "7. a cold run in under a minute          pass"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 3 * (600 + 600 + 300 + 300) == 5400
    assert round((0.973 - 0.743) / (0.886 - 0.830), 1) == 4.1 and "four times wider" in TEX
    assert max(abs(x) for x in (-0.017, 0.037, -0.021, 0.027)) < 0.04
    assert "60 points for A" in TEX  # chapter 6's parser effect
    assert "1\\,800 replies in a file of 166\\,kB" in TEX
    assert len((HERE / "recordings/A.jsonl").read_text().splitlines()) == 1800
    assert 160_000 < (HERE / "recordings/A.jsonl").stat().st_size < 170_000


def test_timing_claims_as_ratios():
    text = (OUT / "s09_timing.txt").read_text()
    cold, warm = (float(x) for x in re.search(r"whole run +cold +([\d.]+) s +warm +([\d.]+)", text)
                  .groups())
    assert cold / warm > 10 and cold < 60 and "over ten times as long" in TEX
    rows = {s: float(w) for s, w in re.findall(r"^(\S+) +cold +[\d.]+ s +warm +([\d.]+) s", text,
                                                   re.M)}
    assert max(rows, key=rows.get) == "free-form"


def test_figure_data_matches_the_outputs():
    scores = (FIG / "scores.csv").read_text()
    assert "tasks,-0.25,0,B,0.8583,0.7434,0.9732" in scores
    assert "likelihood,3.25,2,A,0.9033,0.8698,0.9368" in scores
    timing = (FIG / "timing.csv").read_text().splitlines()
    assert timing[0] == "suite,x,cold,warm" and len(timing) == 5
