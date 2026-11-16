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
    ("a slice at 0.21 fails", "s01_acceptance", "bad slice: FAIL: slice small at 0.210"),
    ("an overall 0.76 whose interval reaches 0.72 fails", "s01_acceptance", "bad overall: FAIL: overall 0.760, interval reaches 0.720 < 0.75"),
    ("a noisy slice at 0.45 whose interval reaches 0.60 passes", "s01_acceptance", "noisy slice: pass"),
    ("2\\,000 test scenes with 6\\,553 objects", "s02_generator", "test set: 2000 scenes, 6553 objects"),
    ("103 to 142 scenes per cell", "s02_generator", "scenes per cell: 103 to 142, over 16 cells"),
    ("each knob value in 978 to 1\\,022 scenes", "s02_generator", "background: plain 978 scenes, texture 1022 scenes"),
    ("24\\,475 weights, trained in 3.7 minutes on the laptop (one CPU thread); loss from 3.475 at step 2\\,000 to 1.577 at step 10\\,000", "s03_detector",
     "24,475 weights; trained in 3.7 min on the laptop step 2000 loss 3.475"),
    ("to 1.577 at step 10\\,000", "s03_detector", "step 10000 loss 1.577"),
    ("mAP 0.531, 95\\,\\% interval 0.516 to 0.546", "s04_overall", "mAP 0.531, 95 % interval 0.516 to 0.546"),
    ("with an interval of $\\pm 0.015$", "s04_overall", "0.516 to 0.546"),
    ("Small 0.290, large 0.740; grey 0.458, colour 0.604; plain 0.603, texture 0.462; sparse 0.650, crowded 0.496", "s05_slices",
     "small: mAP 0.290 (0.270 to 0.312) large: mAP 0.740 (0.725 to 0.761) grey: mAP 0.458 (0.441 to 0.481) colour: mAP 0.604"),
    ("sparse 0.650, crowded 0.496", "s05_slices", "sparse: mAP 0.650 (0.629 to 0.682) crowded: mAP 0.496"),
    ("plain 0.603, texture 0.462", "s05_slices", "plain: mAP 0.603 (0.582 to 0.625) texture: mAP 0.462"),
    ("crowded: 0.114 (0.091 to 0.143)", "s05_slices", "small / grey / texture / crowded: mAP 0.114 (0.091 to 0.143)"),
    ("93 true boxes moved. At IoU 0.5: 0.800 clean, 0.795 bugged. At IoU 0.75: 0.467 clean, 0.432 bugged", "s06_label_bug",
     "true boxes moved: 93 IoU 0.5: clean labels, mAP 0.800 (0.780 to 0.818) IoU 0.5: bugged labels, mAP 0.795"),
    ("At IoU 0.75: 0.467 clean, 0.432 bugged", "s06_label_bug",
     "IoU 0.75: clean labels, mAP 0.467 (0.438 to 0.495) IoU 0.75: bugged labels, mAP 0.432"),
    ("Overall 0.531 to 0.546; worst cell 0.114 to 0.146; small $+0.028$, texture $+0.030$; grey 0.458 to 0.439, $-0.019$", "s07_oversample",
     "overall: first 0.531, oversampled 0.546, change +0.015 small: first 0.290, oversampled 0.318, change +0.028"),
    ("grey 0.458 to 0.439, $-0.019$", "s07_oversample", "grey: first 0.458, oversampled 0.439, change -0.019"),
    ("texture $+0.030$", "s07_oversample", "texture: first 0.462, oversampled 0.492, change +0.030"),
    ("The worst cell gains 0.032 and the aggregate 0.015", "s07_oversample",
     "small / grey / texture / crowded: first 0.114, oversampled 0.146, change +0.032"),
    ("Overall 0.531 to 0.733; small 0.290 to 0.576; large 0.740 to 0.887", "s08_finer",
     "overall: first 0.531, 16 x 16 0.733, change +0.201 small: first 0.290, 16 x 16 0.576, change +0.286"
     " large: first 0.740, 16 x 16 0.887, change +0.147"),
    ("small objects most, 0.286", "s08_finer", "small: first 0.290, 16 x 16 0.576, change +0.286"),
    ("worst cell 0.114 to 0.224", "s08_finer", "small / grey / texture / crowded: first 0.114, 16 x 16 0.224, change +0.111"),
    ("Both candidates pass", "s09_suite", "oversampled: pass 16 x 16: pass"),
    ("on the golden set's 106 grey scenes $-0.025$ ($-0.075$ to $+0.033$); on the test set's 982, $-0.019$ ($-0.036$ to $-0.001$)",
     "s09_suite", "golden set, 106 scenes: -0.025 (-0.075 to +0.033) test set, 982 scenes: -0.019 (-0.036 to -0.001)"),
    ("4 boxes above 0.3, a cross at 0.63, a triangle at 0.45, a circle at 0.39", "s10_limits",
     "ring: 4 boxes above 0.3; the three most confident: cross 0.63 at [45, 24, 54, 33] triangle 0.45 at [37, 33, 47, 42]"
     " circle 0.39"),
    ("11 boxes above 0.3, the most confident a cross at 0.74 and two triangles at 0.73 and 0.71", "s10_limits",
     "photograph: 11 boxes above 0.3; the three most confident: cross 0.74 at [25, 30, 33, 38] triangle 0.73 at [31, 42, 38, 48]"
     " triangle 0.71"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    iou = {r["iou"]: r for r in table("iou.csv")}
    assert (iou["0.50"]["clean"], iou["0.50"]["bugged"], iou["0.75"]["clean"], iou["0.75"]["bugged"]) == ("0.800", "0.795", "0.467", "0.432")
    rows = {r["slice"]: r for r in table("slices.csv")}
    assert rows["worst cell"]["finer"] == "0.224" and rows["grey"]["oversampled"] == "0.439"
    changes = [float(r["finer"]) - float(r["first"]) for r in rows.values()]
    assert round(min(changes), 2) == 0.11 and round(max(changes), 2) == 0.29
    assert "better on every slice by 0.11 to 0.29" in TEX and "every slice up by 0.15 to 0.29" in TEX


def test_hand_numbers():
    assert round(0.740 - 0.290, 2) == 0.45 and "0.45 between small and large" in TEX
    assert [round(a - b, 2) for a, b in ((0.604, 0.458), (0.603, 0.462), (0.650, 0.496))] == [0.15, 0.14, 0.15]
    assert round(0.035 / 0.005) == 7 and "seven times as much" in TEX
    assert round(0.733 - 0.531, 2) == 0.20 and "by 0.20 to 0.733" in TEX
    assert "cells from 0.114 to 0.985" in TEX and "On the 135 scenes" in TEX
