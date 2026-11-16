"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "16-straighter-and-faster-paths"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("is at sliced Wasserstein distance 0.057", "s01_one_step", "true samples:    SW 0.057"),
    ("At 100 steps the flow puts 93.3\\,\\%", "s01_one_step", "100 Euler steps: SW 0.133, 8 modes, on a cluster 0.933"),
    ("at a distance of 1.338 from the data", "s01_one_step", "1 Euler steps: SW 1.338, 0 modes, on a cluster 0.000"),
    ("0.6\\,\\% of the pairs of chords cross, against 25.3\\,\\%", "s02_crossing", "independent pairs: 0.253"),
    ("0.6\\,\\% of the pairs of chords cross, against 25.3\\,\\%", "s02_crossing", "flow's pairs:      0.006"),
    ("Its paths are 72\\,\\% longer", "s02_crossing", "flow's paths: 0.722 longer"),
    ("85.5\\,\\% on a cluster and a distance of 0.124", "s04_reflow", "reflow 1,   1 steps: SW 0.124, 8 modes, on a cluster 0.855"),
    ("against 90.7\\,\\% and 0.130 for the reflow at 100 steps", "s04_reflow",
     "reflow 1, 100 steps: SW 0.130, 8 modes, on a cluster 0.907"),
    ("equally curved, 0.74 and 0.76", "s03_straightness", "trained flow: straightness 0.7408"),
    ("equally curved, 0.74 and 0.76", "s03_straightness", "exact field : straightness 0.7625"),
    ("from 0.7408 to 0.0002 and the one-step miss from 1.89 to 0.0025", "s05_straighter",
     "reflow 1: straightness 0.0002, one step misses by 0.0025"),
    ("The second reflow is no straighter, 0.0003", "s05_straighter", "reflow 2: straightness 0.0003"),
    ("82.8\\,\\% on a cluster against 85.5\\,\\%", "s05_straighter", "1 step : SW 0.131, 8 modes, on a cluster 0.828"),
    ("almost no crossings (0.5\\,\\%)", "s05_straighter", "one step misses by 1.8931, crossings 0.0051"),
    ("at distance 0.043 from the teacher's, below the 0.057", "s06_bias", "SW to the teacher 0.043, to the data 0.130"),
    ("the teacher's own 0.119, and the second reflow 0.134", "s06_bias", "SW to the data 0.119"),
    ("the teacher's own 0.119, and the second reflow 0.134", "s06_bias", "SW to the teacher 0.050, to the data 0.134"),
    ("from 5.80 to 1.00", "s07_minibatch_ot", "independent pairs: mean squared length 5.795"),
    ("from 5.80 to 1.00", "s07_minibatch_ot", "matched     pairs: mean squared length 0.999"),
    ("The flow is nearly straight, 0.0025", "s07_minibatch_ot", "straightness 0.0025"),
    ("One step puts 74.6\\,\\% of the points on a cluster", "s07_minibatch_ot", "1 step : SW 0.097, 8 modes, on a cluster 0.746"),
    ("puts 89.5\\,\\% of its points on a cluster", "s08_cd", "1 step : SW 0.131, 8 modes, on a cluster 0.895"),
    ("raises the share to 91.4\\,\\% and the distance to 0.153", "s08_cd", "2 steps: SW 0.153, 8 modes, on a cluster 0.914"),
    ("28.5\\,\\% of its one-step samples on a cluster, 50.8\\,\\% with two", "s09_ct",
     "1 step : SW 0.238, 8 modes, on a cluster 0.285"),
    ("28.5\\,\\% of its one-step samples on a cluster, 50.8\\,\\% with two", "s09_ct",
     "2 steps: SW 0.157, 8 modes, on a cluster 0.508"),
    ("0.486 against the data's 1.418, the distance 0.960", "s10_collapse", "the data's spread per coordinate: 1.418"),
    ("0.486 against the data's 1.418, the distance 0.960", "s10_collapse", "t = 1, 0.5, 0.1: 0.486, 0.772, 0.981"),
    ("0.486 against the data's 1.418, the distance 0.960", "s10_collapse", "one step: SW 0.960, 0 modes, on a cluster 0.000"),
    ("(10.5\\,\\% on a cluster)", "s10_collapse", "one step: SW 0.386, 0 modes, on a cluster 0.105"),
    ("the first reflow 4.07 million", "s11_compare", "reflow 1: 4.07 M training calls"),
    ("distillation 6.14 million", "s11_compare", "consistency distillation: 6.14 M training calls"),
    ("what the flow costs, 1.54 million calls", "s11_compare", "minibatch OT: 1.54 M training calls"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_calls_caption():
    r = {int(x["calls"]): x for x in rows("calls_flows.csv")}
    assert round(float(r[1]["flow"]), 2) == 1.34 and float(r[1]["flow"]) > 0.6
    assert all(0.12 <= float(r[c][k]) < 0.135 for c in r for k in ("reflow1", "reflow2"))
    assert all(float(r[c]["ot"]) == min(float(r[c][k]) for k in ("flow", "reflow1", "reflow2", "ot"))
               for c in r)
    assert round(float(r[4]["ot"]), 3) == 0.068 and round(float(r[1]["ot"]), 3) == 0.097
    assert round(float(r[128]["flow"]), 3) == 0.133


def test_onestep_caption():
    r = rows("onestep.csv")
    flow = [(float(x["xf"]) ** 2 + float(x["yf"]) ** 2) ** 0.5 for x in r]
    assert max(flow) < 0.6
    ring = [(float(x["xr"]) ** 2 + float(x["yr"]) ** 2) ** 0.5 for x in r]
    assert sum(1.6 < v < 2.4 for v in ring) > 900


def test_paths_caption():
    r = rows("paths.csv")
    end = r[-1]
    radii = [(float(end[f"rx{i}"]) ** 2 + float(end[f"ry{i}"]) ** 2) ** 0.5 for i in range(40)]
    assert sum(1.6 < x < 2.4 for x in radii) >= 36
