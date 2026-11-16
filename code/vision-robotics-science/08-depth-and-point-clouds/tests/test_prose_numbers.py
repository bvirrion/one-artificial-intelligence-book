"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("disparities 10.13 to 10.28 pixels, depths 2.723 to 2.765\\,m", "s01_row", "disparity 10.13 pixels, depth 2.765 m, true 2.762 m"),
    ("disparities 10.13 to 10.28 pixels, depths 2.723 to 2.765\\,m", "s01_row", "disparity 10.28 pixels, depth 2.723 m, true 2.762 m"),
    ("$f = 140$ pixels, $b = 0.2$\\,m", "s01_row", "images 160 x 120, f = 140 pixels, baseline 0.2 m"),
    ("depth errors of 0.024\\,m at 2\\,m, 0.149\\,m at 6\\,m and 0.271\\,m at 8\\,m", "s02_error",
     "1.5-2.5 m (2041 pixels): disparity error 0.13, depth error 0.024 m, rule 0.024 m"),
    ("depth errors of 0.024\\,m at 2\\,m, 0.149\\,m at 6\\,m and 0.271\\,m at 8\\,m", "s02_error",
     "5-7 m (1328 pixels): disparity error 0.13, depth error 0.149 m, rule 0.141 m"),
    ("depth errors of 0.024\\,m at 2\\,m, 0.149\\,m at 6\\,m and 0.271\\,m at 8\\,m", "s02_error",
     "7-9.5 m ( 141 pixels): disparity error 0.14, depth error 0.271 m, rule 0.275 m"),
    ("0.08 to 0.15 pixels everywhere", "s02_error", "3.5-5 m (1751 pixels): disparity error 0.08"),
    ("0.08 to 0.15 pixels everywhere", "s02_error", "2.5-3.5 m (4159 pixels): disparity error 0.15"),
    ("the best cost is 0.0686 and four pixels in five are right", "s03_wall",
     "lower half: median best cost 0.0686; 19% of 9420 pixels off by more than 1"),
    ("the median depth is 3.4\\,m for a wall at 9.0\\,m", "s03_wall",
     "back wall: median best cost 0.0000; 76% of 960 pixels off by more than 1 median depth found 3.4 m, true 9.0 m"),
    ("Trained in 4.9 minutes; mean relative error 0.019, from 0.009 for pixels 7 to 10\\,m away to 0.047 at 5 to 7\\,m",
     "s04_mono", "trained in 4.9 minutes; mean relative error 0.019"),
    ("from 0.009 for pixels 7 to 10\\,m away to 0.047 at 5 to 7\\,m", "s04_mono",
     "pixels 5-7 m away: relative error 0.047 pixels 7-10 m away: relative error 0.009"),
    ("the error goes from 0.019 to 0.501", "s05_scaled", "twice as large: relative error 0.501; median predicted 5.54 m, true 11.40 m"),
    ("median depth predicted 5.54\\,m for 5.70\\,m", "s05_scaled", "as trained: relative error 0.019; median predicted 5.54 m, true 5.70 m"),
    ("The two sets of images do not differ at all", "s05_scaled", "largest difference between the images: 0.0"),
    ("0.021 rescaled at both scales, factors 1.003 and 2.006", "s06_scale_invariant",
     "l1, twice as large: error 0.501 as predicted, 0.021 rescaled; factor 2.006"),
    ("Scale-invariant model: 0.125 and 0.440 as predicted, 0.023 rescaled at both scales, factors 0.894 and 1.787",
     "s06_scale_invariant", "si, as trained: error 0.125 as predicted, 0.023 rescaled; factor 0.894"),
    ("Scale-invariant model: 0.125 and 0.440 as predicted, 0.023 rescaled at both scales, factors 0.894 and 1.787",
     "s06_scale_invariant", "si, twice as large: error 0.440 as predicted, 0.023 rescaled; factor 1.787"),
    ("1\\,024 points with their colours, from $(-4.0, 1.56, 0.0)$ to $(4.0, 9.0, 4.55)$\\,m; 49\\,\\% on the floor", "s07_cloud",
     "from [-4.0, 1.56, 0.0] to [4.0, 9.0, 4.55] m (x, y, z) points on the floor (|z| < 1 cm): 49%"),
    ("In height order: accuracy 0.806. Shuffled: 0.236", "s08_ordered",
     "points in height order: accuracy 0.806 the same points shuffled: accuracy 0.236"),
    ("trained in 4 seconds", "s08_ordered", "trained in 4 s"),
    ("Trained in 76 seconds; 75\\,141 weights", "s09_pointnet", "trained in 76 s; 75141 weights"),
    ("Accuracy 1.000 in height order and 1.000 shuffled", "s09_pointnet",
     "points in height order: accuracy 1.000 the same points shuffled: accuracy 1.000"),
    ("do not differ at all", "s09_pointnet", "largest difference between the logits of a cloud and of its shuffle: 0.0e+00"),
    ("max pooling 1.000 and 1.000; mean 0.976 and 0.940; sum 0.988 and 0.976", "s10_pooling",
     "max pooling: accuracy 1.000 on 128 points, 1.000 on 64 mean pooling: accuracy 0.976 on 128 points, 0.940 on 64"
     " sum pooling: accuracy 0.988 on 128 points, 0.976 on 64"),
    ("median 40, from 23 to 58", "s11_critical", "critical points per cloud of 128: median 40, from 23 to 58"),
    ("median 31 for cones, 33 for cubes and 43 for spheres, cylinders and tori", "s11_critical",
     "sphere: median 43 cube: median 33 cylinder: median 43 cone: median 31 torus: median 43"),
    ("Cloud 0 reduced to its 39 critical points: logits change by $1.9 \\times 10^{-6}$", "s11_critical",
     "cloud 0 reduced to its 39 critical points: logits change by 1.9e-06"),
    ("cube 0.856, cylinder 0.073, cone 0.246, torus 0.221; to a second sphere 0.259", "s12_chamfer",
     "sphere 0.000, cube 0.856, cylinder 0.073, cone 0.246, torus 0.221 from the first sphere to the second: 0.259"),
    ("0.741 at random, 0.433 by farthest point sampling", "s12_chamfer",
     "random sampling, 32 of 128 points: coverage 0.741 (median of 500 clouds)"),
    ("0.741 at random, 0.433 by farthest point sampling", "s12_chamfer",
     "farthest point sampling, 32 of 128 points: coverage 0.433 (median of 500 clouds)"),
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


def test_pooling_figure_numbers():
    rows = {int(r["points"]): r for r in table("pooling.csv")}
    assert rows[64]["max"] == "1.000" and rows[32]["max"] == "0.986"
    low = [float(rows[8][k]) for k in ("max", "mean", "sum")]
    assert min(low) == 0.718 and max(low) == 0.746
    assert "0.986 at 32; at 8 points the three are between 0.718 and 0.746" in TEX
    assert round(max(low) - min(low), 3) <= 0.03 and "within three points of one another" in TEX


def test_hand_numbers():
    assert round(0.976 - 0.940, 3) == 0.036 and "mean pooling loses 3.6 points" in TEX
    assert round(0.741 / 0.433, 1) == 1.7 and "1.7 times as tightly" in TEX
    assert round(0.149 - 0.141, 3) == 0.008 and "within 8\\,mm" in TEX
    assert round(140 * 0.2 / 10.15, 3) == 2.759


def test_stereo_figure_matches_step():
    sys.path.insert(0, str(HERE / "figures"))
    rows = table("stereo.csv")
    assert [r["measured"] for r in rows] == ["0.024", "0.043", "0.048", "0.149", "0.271"]
