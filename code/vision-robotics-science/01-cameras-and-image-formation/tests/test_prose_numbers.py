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
    ("At 1 metre the near face is 0.5 wide and the far face 0.333", "s01_corners", "cube 1 m away: near face 0.500 wide, far face 0.333 wide"),
    ("at 4 metres, 0.125 and 0.111", "s01_corners", "cube 4 m away: near face 0.125 wide, far face 0.111 wide"),
    ("The cube is 0.5 wide at 1 metre and at 4", "s02_no_divide", "cube 4 m away: near face 0.500 wide, far face 0.500 wide"),
    ("The vector $(0.125, 0.125, -0.5)$", "s03_homogeneous", "-0.5 times: (+0.125, +0.125, -0.500) -> (-0.250, -0.250)"),
    ("The near face is 28 pixels wide at 1 metre and 7 at 4 metres", "s04_intrinsics", "near face 28.000 pixels wide"),
    ("The near face is 28 pixels wide at 1 metre and 7 at 4 metres", "s04_intrinsics", "near face 7.000 pixels wide"),
    ("the nearest corner is 2.66 metres away", "s05_pose", "depth 2.66 m"),
    ("at row 58.9 of 64", "s05_pose", "divided anyway: pixel (32.0, 58.9)"),
    ("with a depth of $-1.19$, and says it is not visible", "s05_pose", "lab: pixel (32.0, 58.9), depth -1.19, visible False"),
    ("The lamp is above the camera, $y = -0.57$", "s05_pose", "(+0.00, -0.57, -1.19)"),
    ("grows from 42 to 434 pixels and the field of view narrows from 74.6 to 8.4 degrees", "s06_dolly", "1.0 m 42 74.6 deg 28.0 16.8 21.0"),
    ("grows from 42 to 434 pixels and the field of view narrows from 74.6 to 8.4 degrees", "s06_dolly", "8.0 m 434 8.4 deg 28.0 26.3 78.9"),
    ("the far face grows from 16.8 to 26.3, and the wall from 21 to 79", "s06_dolly", "8.0 m 434 8.4 deg 28.0 26.3 78.9"),
    ("The cube covers 19.1\\,\\% of the image at every distance; the wall goes from 2.6 to 48.3\\,\\%, the sky from 40.4 to 0",
     "s07_render", "1.0 m 19.1% 2.6% 37.8% 40.4% 1.4e-14"),
    ("the wall goes from 2.6 to 48.3", "s07_render", "6.0 m 19.1% 48.3% 32.5% 0.0% 1.4e-14"),
    ("within $1.4 \\times 10^{-14}$ pixels", "s07_render", "2.5 m 19.1% 28.3% 35.2% 17.4% 7.1e-15"),
    ("The edge's ends move in by 2.45 pixels and its middle by 1.31", "s08_distortion",
     "distorted: ends at v = 6.45 and 6.45, middle at v = 5.31, bowed by -1.14 pixels"),
    ("The first-order inverse is 0.77 pixels off", "s08_distortion", "first order: radius 0.693369, error 0.769 pixels"),
    ("from 0.068 to $2.7 \\times 10^{-5}$ to $4.2 \\times 10^{-12}$", "s08_distortion", "Newton step 1: radius 0.705893, error 6.8e-02"),
    ("from 0.068 to $2.7 \\times 10^{-5}$ to $4.2 \\times 10^{-12}$", "s08_distortion", "Newton step 2: radius 0.707106, error 2.7e-05"),
    ("from 0.068 to $2.7 \\times 10^{-5}$ to $4.2 \\times 10^{-12}$", "s08_distortion", "Newton step 3: radius 0.707107, error 4.2e-12"),
    ("cuts the false stripes to 0.151 and 0.066", "s09_sampling", "12 cycles 4: 0.500 4: 0.159 4: 0.151"),
    ("cuts the false stripes to 0.151 and 0.066", "s09_sampling", "28 cycles 4: 0.500 4: 0.090 4: 0.066"),
    ("from 0.32 at one photon to 99.97 at 10\\,000", "s10_noise", "1 0.32 0.32 1.00"),
    ("from 0.32 at one photon to 99.97 at 10\\,000", "s10_noise", "10000 99.97 99.96 100.00"),
    ("Four exposures of 25 photons reach 8.57; one of 100 reaches 9.61", "s10_noise", "4 x 25 photons: SNR 8.57; 1 x 100 photons: SNR 9.61"),
    ("with a reprojection error of 0.424 pixels", "s11_calibrate", "closed form: fx 495.72 fy 500.08 cx 331.67 cy 233.87; skew -0.25; reprojection error 0.424"),
    ("Refined, 0.414 pixels", "s11_calibrate", "refined: fx 497.53 fy 502.15 cx 330.98 cy 235.09; reprojection error 0.414"),
    ("The first step sends the focal length to $-548$ and the error from 47 to 967 pixels", "s12_damping", "Gauss-Newton 1: fx -548.3, error 967.311"),
    ("The first step sends the focal length to $-548$ and the error from 47 to 967 pixels", "s12_damping", "start: fx 3000.0, error 47.247"),
    ("2\\,015, 1\\,454, \\dots, and reaches 0.414 pixels at its ninth step", "s12_damping", "damped 1: fx 2015.4, error 14.130"),
    ("2\\,015, 1\\,454, \\dots, and reaches 0.414 pixels at its ninth step", "s12_damping", "damped 9: fx 497.5, error 0.414"),
    ("The first board is 0.629 metres away in one run and 62.898 in the other", "s13_units", "[-0.05 0.031 0.629]"),
    ("The first board is 0.629 metres away in one run and 62.898 in the other", "s13_units", "[-4.95 3.126 62.898]"),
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


def test_dolly_caption():
    rows = table("dolly.csv")
    first = next(r for r in rows if float(r["wall"]) > 64)
    assert first["distance"] == "4.75" and float(next(r for r in rows if r["distance"] == "4.50")["wall"]) < 64
    assert "The wall passes the image's width at 4.58 metres" in TEX
    assert all(r["front"] == "28.00" for r in rows)


def test_convergence_caption():
    rows = table("convergence.csv")
    gn = [float(r["gauss_newton"]) for r in rows if r["gauss_newton"] != "nan"]
    damped = [float(r["damped"]) for r in rows]
    assert round(max(gn)) == 13643 and "peaks at 13\\,643" in TEX
    assert damped == sorted(damped, reverse=True) and damped[9] == 0.414 and damped[8] > 0.414
    assert "level at 0.414 from step 9" in TEX


def test_residual_cloud_is_round_and_within_the_circle_mostly():
    rows = table("residuals.csv")
    du = [float(r["du"]) for r in rows]
    dv = [float(r["dv"]) for r in rows]
    assert len(rows) == 384 and "the 384 corners' residuals" in TEX
    assert abs(sum(du) / len(du)) < 0.05 and abs(sum(dv) / len(dv)) < 0.05
    sd_u = (sum(x * x for x in du) / len(du)) ** 0.5
    sd_v = (sum(x * x for x in dv) / len(dv)) ** 0.5
    assert 0.25 < sd_u < 0.33 and 0.25 < sd_v < 0.33


def test_corner_moves_about_five_pixels():
    rows = table("grid.csv")
    worst = max(((float(r["u"]) - float(r["ud"])) ** 2 + (float(r["v"]) - float(r["vd"])) ** 2) ** 0.5
                for r in rows if r["u"] != "nan")
    assert 4.5 < worst < 5.5 and "the corners move in by about 5 pixels" in TEX
