"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "15-flow-matching"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("to $1.4 \\times 10^{-9}$", "s01_velocity", "div(p v)| 1.4e-09"),
    ("costs about 24 times a step", "s02_cnf", "ratio 24"),
    ("128\\,435 of 499\\,500", "s03_paths", "128435 of 499500 pairs of paths cross"),
    ("Seventeen of 2\\,000 paths are within 0.15", "s03_paths", "17 paths pass within 0.15"),
    ("a spread of 2.73 per axis about a mean of $(-0.31, -0.85)$", "s03_paths",
     "mean velocity [-0.31 -0.85], sd 2.73 per axis"),
    ("It falls from 2.05 in the first 250 steps to 1.82 by step 1\\,000 and ends at 1.80", "s04_cfm",
     "steps    1-250: mean loss 2.0455"),
    ("It falls from 2.05 in the first 250 steps to 1.82 by step 1\\,000 and ends at 1.80", "s04_cfm",
     "steps  751-1000: mean loss 1.8180"),
    ("It falls from 2.05 in the first 250 steps to 1.82 by step 1\\,000 and ends at 1.80", "s04_cfm",
     "steps 3751-4000: mean loss 1.8039"),
    ("The floor is 1.787 per coordinate, and the trained network's 1.805", "s05_floor",
     "per coordinate: 1.7865"),
    ("The floor is 1.787 per coordinate, and the trained network's 1.805", "s05_floor",
     "on this batch 1.8053, above the floor 0.0188"),
    ("A zero field would score 3.007", "s05_floor", "a zero field's is 3.0071"),
    ("ends at 1.810, worse than the 1.805 of the default", "s05_floor", "width 512: last training loss 1.8093"),
    ("and the 1.801 of a network four times narrower", "s05_floor", "width  32: last training loss 1.8011"),
    ("largest at $t = 0.25$, 0.053 per coordinate", "s06_marginal", "t = 0.25: field error 0.0527"),
    ("smallest at $t = 0.75$, 0.002", "s06_marginal", "t = 0.75: field error 0.0021"),
    ("At 100 calls the flow scores 0.167 with 95\\,\\% of its points on a cluster", "s07_sample",
     "100 calls: Euler SW 0.167, 8 modes, on a cluster 0.950"),
    ("At 20 calls nothing changes, 0.169 and 94.5\\,\\%", "s07_sample",
     " 20 calls: Euler SW 0.169, 8 modes, on a cluster 0.945"),
    ("at 10, Euler still has 91.5\\,\\%", "s07_sample", " 10 calls: Euler SW 0.162, 8 modes, on a cluster 0.915"),
    ("at 4 calls Euler scores 0.146, better than at 100, while only 73\\,\\%", "s07_sample",
     "  4 calls: Euler SW 0.146, 8 modes, on a cluster 0.733"),
    ("Heun at 4 calls, two steps, keeps two modes", "s07_sample", "Heun  SW 0.206, 2 modes"),
    ("puts all 4\\,000 samples in a blob of radius 0.27", "s08_wrong_target",
     "end point as velocity:   SW 1.206, 0 modes, on a cluster 0.001; radius 0.27"),
    ("returns a cloud of spread 1.36 and mean radius 0.75", "s08_wrong_target",
     "on a cluster 0.000; radius 0.75, sd 1.36"),
    ("1.420 against 0.565 in sliced distance", "s08_wrong_target", "the starting noise:      SW 0.565"),
    ("within 0.30 of the ODE's at $t = 0.1$, where the field's mean square is 7.5", "s09_vp_path",
     "t = 0.1: error against the probability flow ODE 0.2973 per coordinate, field's own size 7.500"),
    ("within 0.0005 at $t = 0.9$", "s09_vp_path", "t = 0.9: error against the probability flow ODE 0.0005"),
    ("The VP flow scores 0.147 at 100 calls and 0.141 at 20", "s09_vp_path", "VP path SW 0.141, 8 modes"),
    ("The floor ranges from 0.44, for $t$ between 0.1 and 0.3, to 2.76 between 0.7 and 0.9", "s10_t_sampling",
     "0.1-0.3    0.443"),
    ("The floor ranges from 0.44, for $t$ between 0.1 and 0.3, to 2.76 between 0.7 and 0.9", "s10_t_sampling",
     "0.7-0.9    2.761"),
    ("0.017 against 0.023", "s10_t_sampling", "0.3-0.5    1.490     0.0231             0.0165"),
    ("0.110 against 0.020", "s10_t_sampling", "0.0-0.1    0.836     0.0199             0.1103"),
    ("0.129 against 0.169 at 20 calls", "s10_t_sampling", "logit-normal t, 20 Euler calls: SW 0.129"),
    ("94.7 and 94.5\\,\\%", "s10_t_sampling", "SW 0.129, 8 modes, on a cluster 0.947"),
    ("at a Frechet distance of 2.13 from the training digits, as close as real test digits, 2.18", "s11_images",
     "Euler, 100 calls: sure 0.863, Frechet   2.13"),
    ("At 20 calls the distance is 2.41, at 10 calls 3.02, and at 5 calls 5.08", "s11_images",
     "Euler,   5 calls: sure 0.787, Frechet   5.08"),
    ("the classifier is sure of 86\\,\\% of them", "s11_images", "sure 0.863"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_loss_caption():
    r = rows("loss.csv")
    floor = float(r[0]["floor"])
    at1000 = r[3]
    assert at1000["step"] == "875" or int(at1000["step"]) <= 1000
    assert all(float(at1000[k]) - floor < 0.05 for k in ("w32", "w128", "w512"))
    assert all(0.01 <= round(float(r[-1][k]) - floor, 2) <= 0.02 for k in ("w32", "w128", "w512"))


def test_paths_caption():
    r = rows("paths.csv")
    end = r[-1]
    assert end["t"] == "0.00"
    radii = [(float(end[f"fx{i}"]) ** 2 + float(end[f"fy{i}"]) ** 2) ** 0.5 for i in range(40)]
    assert sum(1.6 < x < 2.4 for x in radii) >= 36
