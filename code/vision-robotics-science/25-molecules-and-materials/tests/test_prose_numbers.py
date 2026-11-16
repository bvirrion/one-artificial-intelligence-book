"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("the gap is $0.618 - (-0.618) = 1.236$", "s02_gap",
     "levels: -1.618 -0.618 +0.618 +1.618 gap 1.236"),
    ("and 8\\,700 of them are distinct", "s02_gap",
     "10,000 molecules of 5 to 15 heavy atoms; 8,700 distinct"),
    ("The gap's mean is 0.507 with a spread of 0.407, its median 0.435, and 9.7\\,\\%",
     "s02_gap", "gap: mean 0.507, spread 0.407; deciles 10/50/90: 0.025 / 0.435 / 1.000; "
     "exactly 0: 9.7%"),
    ("sets 22 of the 1\\,024 bits", "s03_fingerprint", "22 of 1024 bits set"),
    ("the trees reach a test error of 0.162 against 0.315", "s03_fingerprint",
     "test error 0.162; the mean 0.315"),
    ("The network's error is 0.088, a little over half the trees' 0.162, after one minute",
     "s04_gnn", "random split: graph network 0.088, boosted trees 0.162; trained in 1 min"),
    ("12\\,\\% of the test molecules have a ring system that training never saw", "s05_scaffold",
     "random : 2,000 to test, 12% with a ring system unseen"),
    ("the network from 0.088 to 0.144, by 64\\,\\%, the trees from 0.162 to 0.208, by 28\\,\\%",
     "s05_scaffold", "scaffold: 2,000 to test, 100% with a ring system unseen; network 0.144, "
     "trees 0.208"),
    ("325 have a copy in training", "s06_duplicates",
     "325 of 2,000 test molecules have a copy in training"),
    ("finds only 118 of them", "s06_duplicates", "comparing the strings as numbered: 118"),
    ("the network 0.034 against 0.098, the trees 0.068 against 0.180", "s06_duplicates",
     "boosted trees: error 0.068 with a copy, 0.180 without"),
    ("raises the network's error from 0.088 to 0.096 and the trees' from 0.162 to 0.177",
     "s06_duplicates", "copies kept together: graph network 0.096, boosted trees 0.177"),
    ("92.1\\,\\% of them are valid; 94.9\\,\\% of the valid ones are distinct, and 87.9\\,\\%",
     "s07_strings", "valid 92.1%; unique among the valid 94.9%; novel among the unique 87.9%"),
    ("80 put more bonds on an atom than its valence allows, 47 open a ring", "s07_strings",
     "why the invalid fail: grammar 30, ring 1, unfinished 47, valence 80"),
    ("91.5\\,\\% are distinct and 90.1\\,\\% of those are new", "s08_grower",
     "valid 100.0%; unique 91.5%; novel among the unique 90.1%"),
    ("45, 37 and 17\\,\\% against the training set's 41, 35 and 24\\,\\%", "s08_grower",
     "training: heavy atoms 10.0 on average; rings 0/1/2: 41% / 35% / 24%"),
    ("Their predicted gap is 0.843, their exact gap 0.819", "s09_screen",
     "screen, top 74 of 7,417 : predicted 0.843, exact 0.819"),
    ("0.949 after 15 rounds and 0.925 after 20", "s09_screen",
     "search, round 20 : predicted 1.111, exact 0.925"),
    ("on molecules of this size, 0.097", "s09_screen",
     "test error on molecules of 12 atoms or more: 0.097"),
    ("wrong by 0.107, and corners, which lose two, by 0.143", "s10_lattice",
     "without wrap: site error inside 0.016, edge 0.107, corner 0.143; cell energy 0.778"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_and_arithmetic():
    splits = table("splits.csv")
    assert [round(float(r["gnn"]), 3) for r in splits] == [0.098, 0.146]
    gen = table("generators.csv")
    assert all(abs(float(r["grower"]) - v) < 6e-4 for r, v in zip(gen, (1.0, 0.915, 0.901),
                                                                   strict=True))
    assert len(table("screen_top.csv")) == 74 and len(table("screen_search.csv")) == 50
    assert round(100 * (0.144 / 0.088 - 1)) == 64 and round(100 * (0.208 / 0.162 - 1)) == 28
    assert round(1.111 - 0.925, 3) == 0.186 and round(0.843 - 0.819, 3) == 0.024
