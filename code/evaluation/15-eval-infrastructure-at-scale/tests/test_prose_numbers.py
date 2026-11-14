"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/15-eval-infrastructure-at-scale.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/15-eval-infrastructure-at-scale"

CLAIMS = [
    ("480 numbers, 960 jobs", "s02_jobs", "960 jobs: one checkpoint"),
    ("a score computed from 37 items as if from 50", "s03_kill",
     "checkpoint  900: 0.514 from 37 items"),
    ("scores every reply 0.25 at every checkpoint", "s07_broken_eval",
     "checks.mixed.40  0.25 0.25 0.25"),
    ("12 checkpoints by 40 suites: 480 cells", "s01_matrix",
     "12 checkpoints x 40 suites = 480 cells"),
    ("959 of 960 jobs reported", "s03_kill", "959 of 960 jobs reported"),
    ("all 480 cells, one of them from 37 items", "s03_kill", "480 cells on the dashboard"),
    ("One cell of the dashboard reads 0.514", "s03_kill", "0.514 from 37 items"),
    ("the right value is 0.620", "s04_atomic", "checkpoint 900: 0.620 from 50 items"),
    ("the cell reads 0.620 from 50 items", "s04_atomic", "after the rerun: 24000 records"),
    ("The second pass runs nothing", "s05_store", "pass 2: 0 jobs run"),
    ("asks for its 24 jobs; a new harness version asks for all 960", "s05_store",
     "at version 2: 24 jobs to run"),
    ("a new harness version asks for all 960", "s05_store", "harness version 2: 960 jobs"),
    ("The 0.620 at checkpoint 900 is 50 records", "s06_provenance", "0.620 over 50 records"),
    ("the same items by exact match climb from 0.46 to 0.62", "s07_broken_eval",
     "exact.mixed.41   0.46 0.54 0.48 0.52 0.54 0.54 0.54 0.62 0.62 0.52 0.58 0.62"),
    ("the null model and the oracle both score 0.25", "s08_sentinels",
     "null 0.25 (should be 0), oracle 0.25 (should be 1)"),
    ("from about 0.90 to 0.96 and above at checkpoint 700", "s09_drift",
     "0.88 0.92 0.88 0.96 0.92 0.90 0.96 0.96 0.96 0.98 0.96 1.00"),
    ("follow the full matrix with $r = 0.84$", "s10_cost", "r = 0.84"),
    ("a dip from its neighbours", "s03_kill", "checkpoint  800: 0.700 from 50 items"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 12 * 40 == 480 and 12 * 40 * 2 == 960 and 50 - 37 == 13 and 25 // 2 == 12
    assert round(32.6 / 13.6, 1) == 2.4                         # s02, laptop
    assert round(0.23 / 2.1, 2) == 0.11                          # about a tenth
    assert round((0.97 - 0.91) * 100) == 6                       # six points (bridge.py)


def test_figure_data():
    heat = (FIG / "heatmap.csv").read_text()
    assert "8,28,0.514" in heat and "0,40,0.250" in heat and "11,40,0.250" in heat
    assert heat.count("\n") == 1 + 12 * 41
    assert "4,3,0.26,0.37" in (FIG / "cadence.csv").read_text()
