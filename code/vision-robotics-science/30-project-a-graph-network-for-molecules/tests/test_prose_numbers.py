"""Each number the chapter quotes appears in the step output or the figure data it came from;
none of this needs the QM9 table."""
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
    ("On a random split the graph network is better by 9\\,\\%", "s05_acceptance",
     "margin 9% (seeds 7% to 11%); acceptance PASS"),
    ("the network's advantage grows to 15\\,\\%", "s05_acceptance",
     "margin 15% (seeds 14% to 17%); acceptance PASS"),
    ("the worst seed's difference is $+0.0002$\\,eV, and its interval runs from $-0.0040$ to "
     "$+0.0046$", "s01_acceptance",
     "within noise : FAIL; worst seed: difference +0.0002, interval -0.0040 to +0.0046"),
    ("640 of the 40,000 molecules read were left out", None, None),
    ("The gaps average 6.86\\,eV with a spread of 1.28", "s02_data",
     "20,000 molecules; gap 6.86 eV on average, spread 1.28"),
    ("would err by 1.076\\,eV", "s03_baseline", "errs by 1.076 eV"),
    ("The 20,000 molecules fall into 3,029 scaffolds", "s02_data",
     "3,029 scaffolds; the largest group (no ring) holds 2,012"),
    ("A random split leaves 89\\,\\% of the test molecules with a scaffold seen in training",
     "s02_data", "test scaffolds unseen 11%"),
    ("6.94 on average against 6.91", "s02_data", "unseen 100%; mean gap 6.94"),
    ("On the random split the trees err by 0.240\\,eV; on the scaffold split by 0.395",
     "s03_baseline", "chose 0.05/31; test MAE 0.395 eV"),
    ("Their validation error on the scaffold split was 0.319", "s03_baseline",
     "scaffold: validation MAE 0.333 0.319 0.334 0.325"),
    ("the network errs by 0.221\\,eV on the random split, 92\\,\\% of the trees' error",
     "s04_network", "random : trees 0.240 eV, network 0.221 eV; the network's error is 92%"),
    ("On molecules with new scaffolds it errs by 0.334", "s04_network",
     "scaffold: trees 0.395 eV, network 0.334 eV"),
    ("every seed is better than the trees by between 0.054 and 0.066\\,eV", "s05_acceptance",
     "seed 3: trees minus network +0.054, interval +0.038 to +0.070"),
    ("the lowest starting at 0.038", "s05_acceptance", "seed 1: trees minus network +0.066"),
    ("The seeds' spread, 0.329 to 0.341", "s05_acceptance",
     "network by seed 0.334 0.329 0.336 0.341 0.335"),
    ("The default's three seeds average 0.333, the five of", "s06_ablation",
     "default (4 layers, sum, sum and mean) : 0.333 (seeds 0.329 to 0.336)"),
    ("One or two layers give 0.350 and 0.348", "s06_ablation",
     "1 layer : 0.350 (seeds 0.340 to 0.356)"),
    ("0.348, worse than four", "s06_ablation", "2 layers : 0.348 (seeds 0.345 to 0.351)"),
    ("six layers give 0.330, no better than four within their wide range, 0.320 to 0.343",
     "s06_ablation", "6 layers : 0.330 (seeds 0.320 to 0.343)"),
    ("the mean gives 0.334", "s06_ablation", "mean of messages : 0.334"),
    ("the maximum 0.327, a little better, with seeds from 0.319 to 0.335", "s06_ablation",
     "max of messages : 0.327 (seeds 0.319 to 0.335)"),
    ("Pooling by the sum alone is worse on average, 0.342, but its three seeds spread from 0.327 "
     "to 0.355", "s06_ablation", "pool by sum only : 0.342 (seeds 0.327 to 0.355)"),
    ("distances help a little: 0.327 against 0.335", "s07_geometry",
     "graph 0.335, graph with distances 0.327 (seeds 0.313 to 0.333)"),
    ("from 15 to 17\\,\\%", "s07_geometry", "margin 17%; worst seed's interval starts at +0.046"),
    ("they hurt: 0.235 against 0.219", "s07_geometry",
     "graph 0.219, graph with distances 0.235 (seeds 0.227 to 0.239)"),
    ("one seed's interval starting at $-0.009$", "s07_geometry",
     "margin 2%; worst seed's interval starts at -0.009; acceptance FAIL"),
    ("On molecules with three rings, 793 of them, the network errs by 0.271 against the trees' "
     "0.412", "s08_slices", "rings 3 793 0.412 0.271 0.270"),
    ("on two rings by 0.322 against 0.348", "s08_slices", "rings 2 780 0.348 0.322 0.304"),
    ("On the 81 molecules with a single ring the network is worse by a third, 0.589 against "
     "0.446, and distances do not rescue it (0.542)", "s08_slices",
     "rings 1 81 0.446 0.589 0.542"),
    ("80 test molecules have fewer than nine heavy atoms, 24 have a triple bond", "s08_slices",
     "a triple bond True 24"),
    ("a thousand molecules, flatters the reported error by only 0.004\\,eV", "s09_test_reuse",
     "A of 1000: reported 0.312, on B 0.316, flattered by +0.004"),
    ("On 200 molecules the flattery is 0.015, and on 50 it is 0.036", "s09_test_reuse",
     "A of 50: reported 0.292, on B 0.328, flattered by +0.036"),
    ("within 0.005 either way", "s09_test_reuse", "by validation -0.005"),
    ("With only 2,904 training molecules", "s10_limits", "training molecules: 2,904 of 16,000"),
    ("the network 0.355 against 0.322 with all the data, the trees 0.451 against 0.388",
     "s10_limits", "graph: like training 0.355 (all data 0.322), nine atoms 0.353 (0.334)"),
    ("the trees err by 0.531 and the network by 0.649", "s10_limits",
     "trees: like training 0.451 (all data 0.388), nine atoms 0.425 (0.395), fluorine 0.531"),
    ("the network by 0.649", "s10_limits", "fluorine 0.649"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    if step:
        assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_and_arithmetic():
    mae = {r["split"]: r for r in table("mae.csv")}
    assert mae["scaffold"]["trees"] == "0.3948" and mae["random"]["graph"] == "0.2190"
    assert float(mae["scaffold"]["geo"]) < float(mae["scaffold"]["graph"])
    assert float(mae["random"]["geo"]) > float(mae["random"]["graph"])
    ablation = {r["name"]: float(r["mae"]) for r in table("ablation.csv")}
    assert ablation["default"] == 0.3329 and min(ablation, key=ablation.get) == "max"
    assert "0.3329" in TEX
    rings = [int(r["count"]) for r in table("rings.csv")]
    assert rings == [81, 780, 793, 320, 26] and "81, 780, 793, 320 and 26 molecules" in TEX
    assert round(0.334 - 0.221, 2) == 0.11 and round(0.395 - 0.240, 2) == 0.16
    assert round(1 - 0.335 / 0.395, 3) == 0.152 and round(0.012 / 0.060, 1) == 0.2
    assert "2.4 times as many edges per molecule, 51.0 against 21.3" in TEX
    assert round(51.0 / 21.3, 1) == 2.4
    assert "21.3 bonds, 51.0 with distances" in output("s07_geometry")
