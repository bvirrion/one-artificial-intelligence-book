"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("agrees with its expert on 99.93\\% of the frames of ten laps", "s03_clone", "99.93% of 6000 frames"),
    ("on nine roads out of twenty it leaves the road", "s04_drive", "off the road on 9"),
    ("never strays more than 2 cm from its centre", "s01_track", "from -0.019 to 0.020 m"),
    ("the offset and the heading stay within 2 cm and 0.015 rad", "s02_record", "heading from -0.014 to 0.015"),
    ("Thirty thousand pairs", "s02_record", "30000 (state, action) pairs"),
    ("within 0.02 of the expert's on all but 4 frames in 6\\,000", "s03_clone", "99.93% of 6000 frames"),
    ("after 46 to 1\\,894 steps", "s04_drive", "[46, 67, 150, 220, 526, 1311, 1636, 1705, 1894]"),
    ("its 99th percentile of offset is 42 cm against 1.2 cm", "s05_coverage", "99th percentile 0.422"),
    ("its 99th percentile of offset is 42 cm against 1.2 cm", "s05_coverage", "99th percentile 0.012"),
    ("from 20 cm it steers the wrong way", "s05_coverage", "0.20 m: expert -0.200, clone 0.028"),
    ("At 5 cm it corrects a quarter as much", "s05_coverage", "0.05 m: expert -0.050, clone -0.012"),
    ("17 have left the road by step 100 and 50 by step 2\\,000", "s06_horizon", "T = 100: 0.17"),
    ("17 have left the road by step 100 and 50 by step 2\\,000", "s06_horizon", "T = 2000: 0.50"),
    ("0.53 at $T = 10$ and 37.24 at $T = 100$", "s07_quadratic", "10 0.53 1.0 0.10 0.10"),
    ("0.53 at $T = 10$ and 37.24 at $T = 100$", "s07_quadratic", "100 37.24 100.0 1.00 1.00"),
    ("One iteration, 5\\,656 new labels, and the learner stays on all twenty roads", "s08_dagger",
     "DAgger iteration 1, 29656 labels: off the road on 0 of 20 roads"),
    ("the laps reach 4 cm from the centre instead of 2, and the clone stays on all twenty roads", "s09_noise",
     "noise 0.05: offsets in the laps up to 0.040 m; clone off the road on 0 of 20 roads"),
    ("Ten steps before, the car was 2 to 28 cm from the centre", "s10_rock", "0.02 0.02 0.02"),
    ("Ten steps before, the car was 2 to 28 cm from the centre", "s10_rock", "0.24 0.28"),
    ("Every drive ends on the rock, at its first step", "s10_rock", "crashes on 20, at steps 291 to 291"),
    ("on the right every time", "s11_modes", "two modes: crashes on 0 of 20 roads; passes left 0, right 20"),
    ("a crash on every road", "s11_modes", "one mean : crashes on 20 of 20 roads"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def test_the_rock_is_met_on_the_steps_the_comment_says():
    text = (HERE / "steps/s10_rock.py").read_text(encoding="utf8")
    assert "met on steps 291 to 309" in text and "abs(self.t - ROCK) < 10" in text and "ROCK = 300" in text


def test_paths_caption():
    rows = table("paths.csv")
    clone = [r for r in rows if r["clone"] not in ("nan", "")]
    assert len(clone) == 220 and "leaves at step 220" in TEX


def test_coverage_caption():
    rows = table("coverage.csv")
    beyond = sum(float(r["clone"]) for r in rows if float(r["left"]) > 0.02)
    assert round(100 * beyond, 1) == 3.6 and all(float(r["expert"]) == 0 for r in rows if float(r["left"]) > 0.02)
    assert float(rows[-2]["clone"]) > 0 and "3.6\\% of the clone's lie beyond 2.2 cm" in TEX
    assert len(rows) - 1 == 24 and "six bins a decade" in TEX


def test_horizon_caption():
    assert all(float(r["dagger"]) == 0 for r in table("horizon.csv"))
    assert "none of its 100 drives leaves the road" in TEX


def test_labels_caption():
    rows = table("labels.csv")
    clone, dagger = rows[:4], rows[4:]
    assert [float(r["off"]) for r in clone] == [0.5, 0.45, 0.34, 0.36] and float(clone[3]["highest"]) == 1.0
    assert all(float(r["highest"]) == 0 for r in dagger[1:])
    gains = [float(b["labels"]) - float(a["labels"]) for a, b in zip(dagger, dagger[1:], strict=False)]
    assert 4700 < gains[0] < 5700
    assert "from half the roads left to about a third, and one seed of the largest set leaves every road" in TEX


def test_the_quadratic_csv_matches_the_step():
    rows = {r["T"]: r for r in table("quadratic.csv")}
    assert rows["10"]["clone"] == "0.5338" and rows["100"]["clone"] == "37.24" and rows["1000"]["dagger"] == "10"


def test_failure_box_and_solution_quote_the_same_run():
    for text in ("29\\,656 & 0 & $2.6\\times10^{-5}$ & $7.2\\times10^{-4}$", "41\\,656 & 19 & $1.9\\times10^{-5}$",
                 "its turn at 40 cm is $-0.097$"):
        assert text in TEX, text
    assert "cloning leaves 13, 11, 17, 18 and 13 roads of 20" in TEX.lower() or "13, 11, 17, 18 and 13" in TEX
    assert "it leaves 72 roads of 100, against 50" in SOL
