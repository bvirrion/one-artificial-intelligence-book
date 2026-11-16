"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("an untrained field scores 10.1\\,dB and fails", "s01_acceptance", "untrained field: 10.1 dB after 0 s: FAIL"),
    ("The ring looks down on the table top at 3.6\\,degrees, so the top covers 54 of a training view's 4\\,096 pixels. From above, at 42.6\\,degrees, it covers 703",
     "s02_scene", "training ring 40 3.6 1353 54"),
    ("From above, at 42.6\\,degrees, it covers 703", "s02_scene", "held-out above 1 42.6 1928 703"),
    ("512 rays hold 0.12\\,GB, 4\\,096 rays 0.95\\,GB; all 163\\,840 rays of the forty pictures would hold 37.81\\,GB",
     "s03_memory", "163,840 rays x 48 samples: 37.81 GB of activations, over the 1.5 GB cap"),
    ("4\\,096 rays 0.95\\,GB", "s03_memory", "4,096 rays x 48 samples: 0.95 GB of activations, fits"),
    ("in 8.8 minutes: 25.6\\,dB on the training views, 25.5\\,dB on the held-out ring, 19.1\\,dB from above, a gap of 6.6\\,dB",
     "s04_first_run", "training views 25.6 dB, held-out ring 25.5 dB, from above 19.1 dB"),
    ("a gap of 6.6\\,dB", "s04_first_run", "gap from the training views to the view from above: 6.6 dB"),
    ("the table top scores 15.2\\,dB and holds 42\\,\\% of the error, the floor 19.2\\,dB and 46\\,\\%",
     "s05_surfaces", "table top 55 21.3 3% 703 15.2 42%"),
    ("the floor 19.2\\,dB and 46\\,\\%", "s05_surfaces", "floor 1342 24.7 37% 1928 19.2 46%"),
    ("the second ring raises the view from above from 19.1 to 24.5\\,dB; $L = 4$ lowers it to 18.1 and the penalty to 18.4",
     "s06_fixes", "second ring 60 8.9 25.5 24.5"),
    ("$L = 4$ lowers it to 18.1", "s06_fixes", "L = 4 40 7.6 25.0 18.1"),
    ("the penalty to 18.4", "s06_fixes", "density penalty 40 8.2 25.4 18.4"),
    ("151\\,ms per step without the grid, 40\\,ms with it and 20\\,\\% of the cells occupied, at 18.9\\,dB from above against 19.1",
     "s07_grid", "first run, grid: 3,500 steps in 2.3 min, 40 ms per step 20% of cells occupied; from above 18.9 dB: FAIL"),
    ("trains 15\\,000 steps in 7.0 minutes and passes at 28.0\\,dB", "s07_grid",
     "second ring, grid, 15,000 steps: 15,000 steps in 7.0 min, 28 ms per step 18% of cells occupied; from above 28.0 dB: PASS"),
    ("a degree moves the image by 1.75 pixels at its centre", "s08_noise", "one degree moves a pixel by 1.75 px at the image centre"),
    ("with poses a degree off, 20.2\\,dB from above and 18.7\\,dB on the ring, in 9.9 minutes with 29\\,\\% of the cells occupied instead of 18",
     "s08_noise", "poses off by 1 degree: last batch 17.6 dB, ring 18.7 dB, above 20.2 dB: FAIL 9.9 min, 29% of cells occupied"),
    ("the last batch reports 17.6\\,dB instead of 25.6", "s08_noise", "exact poses: last batch 25.6 dB, ring 26.8 dB, above 28.0 dB: PASS"),
    ("593\\,024 multiply-adds per point for the paper's network against our 62\\,656", "s09_gpu_tier", "ours: 62,656 multiply-adds per point"),
    ("$1.1 \\times 10^{18}$ operations for a run of 300\\,000 steps against our $3.2 \\times 10^{13}$", "s09_gpu_tier",
     "4,096 rays x 256 points x 300,000 steps: 1.1e+18 FLOP"),
    ("at our 61\\,GFLOP/s on one thread of the laptop, the paper's run would take 0.6 years; done in 1 to 2 days, it ran at 6.5 to 13.0\\,TFLOP/s",
     "s09_gpu_tier", "our rate on one thread: 61 GFLOP/s; the paper's run at that rate: 0.6 years the paper's run in 1 to 2 days: 6.5 to 13.0 TFLOP/s"),
    ("scores 28.0\\,dB against the room as trained, 24.2\\,dB once the sphere has moved 30\\,cm, and 25.1\\,dB under a light from the other side",
     "s10_limits", "the sphere moved 30 cm, from above: 24.2 dB lit from the other side, above: 25.1 dB"),
    ("it scores 17.4\\,dB", "s10_limits", "from 0.2 m up, under the table: 17.4 dB"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def test_figure_data():
    rows = table("curves.csv")
    passing = [r for r in rows if r["run"] == "pass"]
    first_over = next(r for r in passing if float(r["above"]) >= 27.0)
    assert first_over["step"] == "5000" and round(float(first_over["minutes"]), 1) == 3.1
    assert passing[-1]["above"] == "28.02" and round(float(passing[-1]["minutes"]), 1) == 7.0
    assert "crosses the bar at step 5\\,000, after 3.1 minutes, and ends at 28.0\\,dB" in TEX
    late = [float(r["above"]) for r in passing if int(r["step"]) >= 12500]
    assert (min(late), max(late)) == (27.8, 28.11) or (round(min(late), 1), round(max(late), 1)) == (27.8, 28.1)
    surf = {r["surface"]: r for r in table("surfaces.csv")}
    assert (surf["table top"]["first"], surf["table top"]["pass"]) == ("15.15", "26.22")
    assert (surf["floor"]["first"], surf["floor"]["pass"]) == ("19.19", "27.38")
    assert min(surf.values(), key=lambda r: float(r["pass"]))["surface"] == "block"
    for text in ("The table top gains 11.1\\,dB, from 15.2 to 26.2, and the floor 8.2", "the table top rises from 15.2 to 26.2\\,dB and the floor from 19.2 to 27.4"):
        assert text in TEX, text
    cams = table("cameras.csv")
    assert sum(r["g"] == "0" for r in cams) == 40 and sum(r["g"] == "1" for r in cams) == 20


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_derived_numbers():
    assert round(27.0 - 19.1, 1) == 7.9 and round(703 / 54) == 13 and round(10 ** (-27 / 20), 3) == 0.045
    assert round(27.0 - 10.1) == 17 and round(24.5 - 19.1, 1) == 5.4 and round(19.1 - 18.1, 1) == 1.0
    assert round(19.1 - 18.4, 1) == 0.7 and round(27.0 - 24.5, 1) == 2.5 and round(151 / 40, 1) == 3.8
    assert round(28.0 - 24.2, 1) == 3.8 and round(28.0 - 25.1, 1) == 2.9 and round(28.0 - 27.0, 1) == 1.0
    ratio = 593024 * 4096 * 256 * 300000 / (62656 * 512 * 48 * 3500)
    assert 34000 < ratio < 36000 and round(593024 / 62656, 1) == 9.5 and round(4096 * 256 / (512 * 48)) == 43
    assert round(300000 / 3500) == 86
    for text in ("The second ring is worth 5.4\\,dB from above", "Fewer frequencies cost 1.0\\,dB from above",
                 "The penalty costs 0.7\\,dB", "2.5\\,dB short of the bar", "3.8 times less",
                 "Moving the sphere 30\\,cm along the table costs 3.8\\,dB", "Turning the light around costs 2.9\\,dB",
                 "with 1.0\\,dB and three minutes to spare", "about 35\\,000 times our first run: 9.5 times the network per point, 43 times the points per step and 86 times the steps"):
        assert text in TEX, text
    for text in ("the acceptance test fails by 7.9\\,dB", "at thirteen times the area", "The bar sits 17\\,dB above it",
                 "an RMS error of $10^{-27/20} = 0.045$ of the colour range, about 11 levels out of 255"):
        assert text in TEX, text
