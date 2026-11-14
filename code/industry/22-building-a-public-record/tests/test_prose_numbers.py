"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Nine books, 36 projects, 469 steps, each with its captured output, 706 test functions", "s01_inventory",
     "all                              36        469        469        108        706          0"),
    ("the project folders of this series' committed books", "s01_inventory", "commit audited: d02d6fa"),
    ("the script reports all 36 projects as tested", "s02_count", "tested              36 of 36 projects"),
    ("it finds 35 that pass and one whose tests do not finish within five minutes", "s03_run",
     "projects by result: passed 35, time limit 1"),
    ("Thirty-five projects pass on the clean copy, 1,515 tests in all", "s03_run",
     "tests run and passed 1515; reference tests deselected 297"),
    ("Book~9's reasoning-model project does not finish within five minutes", "s03_run",
     "book  9 22-project-a-reasoning-model             time limit"),
    ("Just over half the steps name a seed, 52\\,\\%", "s04_seeds", "steps naming a seed         246 of 469 (52%)"),
    ("Of the three projects whose steps never use the word", "s04_seeds", "projects whose steps name no seed: 3"),
    ("Outputs name the machine in 1\\,\\%, six outputs", "s04_seeds", "outputs naming the machine    6 of 469 (1%)"),
    ("Twenty-eight score three, four score four", "s05_score", "4 points 4, 3 points 28, 2 points 4"),
    ("No project scores five: none has a README", "s05_score", "no project has: README"),
    ("Every project states its code, run order and data", "s06_checklist", "data in the copy       stated in  36 of 36"),
    ("21 of 36 state training details in their steps", "s06_checklist", "training details       stated in  21 of 36"),
    ("29 error bars or seeds, 21 compute", "s06_checklist", "compute stated         stated in  21 of 36"),
    ("Eleven state all five, Book~6's reproducible run among them", "s06_checklist", "all five stated: 11 of 36"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s3 = (OUT / "s03_run.txt").read_text(encoding="utf8")
    assert "deselected 297" in s3 and "16\\,\\% of the collected tests were never run" in TEX
    assert round(100 * 297 / (1515 + 297)) == 16
    assert "in Book~5's long-document project they are 63 of 77" in TEX and 14 + 63 == 77
    assert "17-project-a-reproducible-training-run:" in (OUT / "s06_checklist.txt").read_text(encoding="utf8")
    assert "default\\_rng(15)" in TEX
    step = (ROOT / "code/mathematics/15-project-fit-a-curve-with-hand-derived-gradients/steps/s01_data.py")
    assert "default_rng(15)" in step.read_text(encoding="utf8")
    assert "commit d02d6fa" in TEX and "14~November 2026" in TEX
    assert "it missed 16 of Book~10's steps" in TEX and (15 - 6) + (14 - 7) == 16   # exercise 3's counts
    for name in ("score", "projects"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
