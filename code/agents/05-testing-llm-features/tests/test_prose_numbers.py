"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Numbers the prose derives from the outputs are recomputed; the figure data is checked against the steps."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/05-testing-llm-features.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/05-testing-llm-features"

CLAIMS = [
    ("the change fixes 4 replies and breaks 16", "s04_change", "discordant 4/16"),
    ("and the score falls by six points", "s04_change", "feature-v2 - feature-v1: -0.060"),
    ("the ten cases pass under prompt v1", "s02_ten_cases", "prompt v1: 10 cases pass"),
    ("prompt v1 scores 0.950 on the 200 cases, and 3 of the 7 dozens notes", "s03_harness",
     "dozens     0.429 [0.033, 0.825]  n 7"),
    ("with an interval from 0.920 to 0.980", "s03_harness", "all        0.950 [0.920, 0.980]  n 200"),
    ("from 0.033 to 0.825", "s03_harness", "0.429 [0.033, 0.825]"),
    ("The per-dozen interval runs above 1", "s03_harness", "per dozen  0.956 [0.895, 1.016]"),
    ("passes the eleven hand cases", "s04_change", "prompt v2: 11 cases pass"),
    ("0.950 to 0.890", "s04_change", "feature-v2 all        0.890 [0.847, 0.933]"),
    ("The suite has 45, and 16 of them break", "s04_change", "per dozen  0.600 [0.455, 0.745]  n 45"),
    ("a paired difference from $-0.103$ to $-0.017$", "s04_change", "-0.060 [-0.103, -0.017]"),
    ("with a lower end of 0.001", "s05_gate", "accept  feature-v3 - feature-v1: 0.020 [0.001, 0.039]"),
    ("the gate accepts v3 in 3 runs of 10 and rejects it in 7", "s06_flaky",
     "v3 against v1 at temperature 1: accepted in 3 of 10 runs"),
    ("it rejects v2 every time, and v1 against itself in 9 runs of 10", "s06_flaky",
     "v2 against v1 at temperature 1: accepted in 0 of 10 runs"),
    ("it rejects v2 every time, and v1 against itself in 9 runs of 10", "s06_flaky",
     "v1 against v1 at temperature 1: accepted in 1 of 10 runs"),
    ("Nothing about v3 changed between run 1, rejected, and run 2, accepted", "s06_flaky",
     "v3, run 1: reject"),
    ("Nothing about v3 changed between run 1, rejected, and run 2, accepted", "s06_flaky",
     "v3, run 2: accept"),
    ("with 4 samples per case v3 passes all ten runs; with 16 the unchanged v1 passes nine", "s07_samples",
     "k  4: accepted of 10 runs: v3 10"),
    ("with 4 samples per case v3 passes all ten runs; with 16 the unchanged v1 passes nine", "s07_samples",
     "k 16: accepted of 10 runs: v3 10, v2  0, v1  9; 6400 calls per comparison"),
    ("which the feature read as 3 cents", "s08_grow", '"price": 3, "total": 12'),
    ("the harness refuses to compare results across the two versions", "s08_grow", "compare: cannot compare"),
    ("0.480 to 0.970, every one of 98 discordant cases in its favour", "s09_grader_bug",
     "exact text: v3 0.480 [0.411, 0.549], v4 0.970"),
    ("0.480 to 0.970, every one of 98 discordant cases in its favour", "s09_grader_bug", "discordant 98/0"),
    ("a p-value near $10^{-43}$", "s09_grader_bug", "p 1.74e-43"),
    ("all of it from the 101 v3 replies that end in a newline", "s09_grader_bug",
     "v3 replies ending in a newline: 101 of 200"),
    ("the field grader sees no change between v3 and v4", "s09_grader_bug", "0.000 [0.000, 0.000]"),
    ("the shorter prompt v5 loses three points and exits 1", "s10_ci", "gate v4 -> v5: reject  -0.030"),
    ("v6, which adds a worked example, gains half a point and exits 0", "s10_ci", "gate v4 -> v6: accept  0.005"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 7 * 0.429 == pytest.approx(3, abs=0.01) and round(45 * (0.956 - 0.600)) == 16
    assert round(0.950 - 0.890, 2) == 0.06 and 200 - 4 - 16 == 180 and "The other 180" in TEX
    assert 6400 / 400 == 16 and "at 16 times the calls" in TEX
    assert round(0.1 / 0.02) == 5 and "five times the margin" in TEX
    assert round(0.970 - 0.480, 2) == 0.49 and "a gain of 49 points" in TEX
    assert round(0.03 * 200) == 6 and "six plain notes it now misreads" in TEX


def test_figure_data():
    rows = {int(r["n"]): r for r in csv.DictReader((FIG / "gate.csv").open())}
    assert rows[200]["detect3"] == "0.180" and "18 times in 100" in TEX
    assert float(rows[1600]["detect3"]) >= 0.85 and "1\\,600 cases to catch it 85 times in 100" in TEX
    assert float(rows[200]["bound1"]) > 0.9 and round(float(rows[3200]["bound1"]), 1) in (0.6, 0.7)
    assert "two times in three at 3\\,200" in TEX
    changes = list(csv.DictReader((FIG / "changes.csv").open()))
    assert [r["verdict"] for r in changes] == ["start", "reject", "accept", "accept", "reject", "accept"]
    v4, v5 = changes[3], changes[4]
    assert float(v5["high"]) > float(v4["low"])  # v5's interval overlaps v4's
