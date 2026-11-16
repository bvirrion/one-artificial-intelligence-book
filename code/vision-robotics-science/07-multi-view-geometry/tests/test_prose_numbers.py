"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("Camera 2 is half a metre to the right of camera 1, at $(0.5, 0, 1.5)$", "s01_views", "camera 2 at [0.5, 0.0, 1.5]"),
    ("is seen at $(358.3, 243.2)$ and $(366.3, 243.5)$", "s01_views",
     "point 0 [0.55, 7.15, 1.45]: view 1 [358.3, 243.2], view 2 [366.3, 243.5]"),
    ("by $-12.9$ to $20.0$ pixels horizontally and at most 5.9 vertically", "s01_views",
     "horizontal shift between the views: -12.9 to 20.0 pixels; vertical 5.9 at most"),
    ("the median distance is $2.8 \\times 10^{-14}$ pixels; with half a pixel of noise, 0.4", "s02_epipolar",
     "noise 0.5, true pose: median distance to the epipolar line 0.4 pixels"),
    ("Turned one degree about $x$, it is 8.8 and 8.9 pixels; turned one degree about $y$, 0.1 and 0.42", "s02_epipolar",
     "noise 0.0, turned 1 degree about x: median distance to the epipolar line 8.8 pixels"),
    ("Turned one degree about $x$, it is 8.8 and 8.9 pixels; turned one degree about $y$, 0.1 and 0.42", "s02_epipolar",
     "noise 0.5, turned 1 degree about y: median distance to the epipolar line 0.42 pixels"),
    ("differs from the true $E$ by $1.1 \\times 10^{-14}$", "s03_eight_point", "|E - E_true| = 1.1e-14"),
    ("its singular values are 0.7071, 0.7071 and 0", "s03_eight_point", "singular values of E: [0.7071, 0.7071, 0.0]"),
    ("Coordinates reach 527 pixels, and the equations mix terms of $3 \\times 10^5$", "s04_normalise",
     "pixel coordinates up to 527: the equations mix terms of size 3e+05 and 1"),
    ("On raw pixels the epipolar error is 4.98 pixels on the matches and 4.85 on new points; normalised, 0.54 and 0.65",
     "s04_normalise", "normalised False: epipolar error 4.98 pixels on the matches, 4.85 on new points"),
    ("On raw pixels the epipolar error is 4.98 pixels on the matches and 4.85 on new points; normalised, 0.54 and 0.65",
     "s04_normalise", "normalised True: epipolar error 0.54 pixels on the matches, 0.65 on new points"),
    ("its rotation is 0.4 degrees from the truth", "s05_poses",
     "pose 0: in front of both cameras 100%; rotation off by 0.4 degrees; t . t_true +1.00"),
    ("poses 2 and 3 a rotation 179.6 degrees off", "s05_poses",
     "pose 3: in front of both cameras 0%; rotation off by 179.6 degrees; t . t_true -1.00"),
    ("a median error of $5.5 \\times 10^{-12}$\\,mm", "s06_triangulate", "noise 0.0: median error 5.5e-12 mm"),
    ("66\\,mm in the median, 43\\,mm for points 4 to 5\\,m away, and 117\\,mm", "s06_triangulate",
     "noise 0.5: median error 66 mm; points 4-5 m away 43 mm, 7-8 m away 117 mm"),
    ("37 of the 200 matches are wrong. On all the matches, the estimate is 19.5 pixels off", "s07_ransac",
     "37 wrong matches; all matches: error on new points 19.5 pixels"),
    ("RANSAC with 26 draws keeps 138 inliers, of which 1 is wrong, and its estimate is 0.60 pixels off", "s07_ransac",
     "RANSAC, 26 draws: 138 inliers, of which 1 wrong; error on new points 0.60 pixels"),
    ("The formula gives 26, 78 and 1\\,177 draws, and the simulated runs contain a clean sample 99.2, 99.1 and 98.7", "s08_iterations",
     "outliers 50%: N = 1177 draws; at least one clean sample in 98.7% of runs"),
    ("in 16 of 20 runs at 20\\,\\% of outliers, and in none at 50", "s08_iterations",
     "26 draws at 20% outliers: an estimate within 1 pixel on new points in 16 of 20 runs"),
    ("in 16 of 20 runs at 20\\,\\% of outliers, and in none at 50", "s08_iterations",
     "26 draws at 50% outliers: an estimate within 1 pixel on new points in 0 of 20 runs"),
    ("The steps are 0.50 and 1.00\\,m; the largest pixel difference between the two scenes is 0", "s09_scale",
     "largest pixel difference between the two scenes: 0.0e+00, 0.0e+00"),
    ("off by 37, 98, 103 and 162\\,mm in the median, and their rotations by 0.56, 0.61, 0.55 and 0.47", "s10_chain",
     "view 5: position off by 162 mm, rotation off by 0.47 degrees"),
    ("174 parameters and 500 residuals; the Jacobian has 3\\,900 nonzero entries, 4.5\\,\\%", "s11_bundle",
     "174 parameters, 500 residuals; the Jacobian has 3900 nonzero entries, 4.5% of them"),
    ("falls from 2.47 pixels for the chain to 0.40", "s11_bundle",
     "reprojection error, root mean square: 2.47 pixels chained, 0.40 after"),
    ("off by 5, 11, 12 and 23\\,mm, the rotations by 0.10 to 0.32 degrees", "s11_bundle",
     "view 5: position off by 23 mm, rotation off by 0.32 degrees"),
    ("the error is 0.49 pixels on the matches but 5.4 off the wall, and the pose is 2.3 degrees off in rotation and 50 degrees",
     "s12_plane", "error 0.49 pixels on the matches, 5.4 off the wall the pose: rotation off by 2.3 degrees, t by 50 degrees"),
    ("For the wall, three singular values are equally small, $3.7$, $2.5$ and $2.1 \\times 10^{-3}$", "s12_plane",
     "wall: smallest singular values 1.7e-01 3.7e-03 2.5e-03 2.1e-03"),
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
    drift = table("drift.csv")
    assert [int(r["chained"]) for r in drift] == [0, 37, 98, 103, 162]
    assert [int(r["bundle"]) for r in drift] == [0, 5, 11, 12, 23]
    ransac = {r["outliers"]: float(r["formula"]) for r in table("ransac.csv")}
    assert round(ransac["0.20"]) == 25 and round(ransac["0.60"], -3) == 7000
    assert "Twenty per cent of outliers need 26 draws, sixty per cent about 7\\,000" in TEX
    assert "162 against 23\\,mm at the last view" in TEX


def test_hand_numbers():
    assert round(1 - (1 - 0.5 ** 8) ** 26, 3) == 0.097
    assert round(2.7e5 / 3.0e4) == 9 and round(2.7e5 / 59, -2) == 4600
    assert round(float(np.degrees(np.arctan(0.5 / 6))), 1) == 4.8
    assert round(18 ** 2 * 0.5 * 2 ** 0.5 / (500 * 0.1), 1) == 4.6
