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
    ("Peak alpha 0.783; standard deviations 3.35 and 1.34 pixels", "s01_one_splat",
     "peak alpha 0.783 at row 16, column 12 axes of the covariance: sigma 3.35 and 1.34 px"),
    ("the footprint is 147 pixels, and the ellipse at 3.26 standard deviations has an area of 149.4", "s01_one_splat",
     "footprint: 147 pixels; the ellipse at 3.26 sigma has area 149.4"),
    ("The two images differ by at most $7.8 \\times 10^{-16}$; the background keeps a median of 0.618 of the light and at least 0.0101",
     "s02_composite", "largest difference 7.8e-16 light left for the background: median 0.618, lowest 0.0101"),
    ("a median of 4 splats reach a pixel, at most 11", "s02_composite", "splats reaching a pixel: median 4, most 11 of 40"),
    ("centre at pixel (17.8, 15.1), 4.00\\,m deep; the Jacobian gives a variance of 4.472 along $u$ where the samples give 4.578, a relative error of 0.0229",
     "s03_project", "centre [17.8 15.1], depth 4.00 m Jacobian [[4.472, 0.474], [0.474, 0.267]] Monte Carlo [[4.578, 0.484], [0.484, 0.27]] relative error 0.0229"),
    ("0.006, 0.018 and 0.068 at the centre of the $48^\\circ$ lens", "s04_edge",
     "48 deg centre 0.1 0.006 0.00 48 deg centre 0.3 0.018 0.00 48 deg centre 0.6 0.068 0.00"),
    ("0.005, 0.031 and 0.143 at the edge of the $116^\\circ$ lens, whose centre is off by 0.32 pixels", "s04_edge",
     "116 deg edge 0.1 0.005 0.01 116 deg edge 0.3 0.031 0.07 116 deg edge 0.6 0.143 0.32"),
    ("200 splats: 8.6\\,ms per image and 2\\,800 numbers; the NeRF with 48 samples per ray: 127\\,ms per image and 63\\,236 numbers; a ratio of 15",
     "s05_render", "200 splats: 8.6 ms per image, 2800 numbers NeRF, 48 samples per ray: 127 ms per image, 63236 numbers ratio 15"),
    ("Fitted in 3.3 minutes on the laptop (one CPU thread); PSNR 25.5\\,dB on the training views and 24.3\\,dB on the held-out views",
     "s06_fit", "fitted in 3.3 min; 500 splats training views: PSNR 25.5 dB held-out views: PSNR 24.3 dB"),
    ("reached 24.9\\,dB held-out in 6.6 minutes", "s06_fit", "chapter 9's NeRF (L = 6): held-out 24.9 dB, trained in 6.6 min"),
    ("between 24.7 and 26.1\\,dB", "s06_fit", "step 2500: PSNR on the view 24.7 dB, held-out 24.4 dB step 3000: PSNR on the view 26.1 dB"),
    ("from random points: 22.6\\,dB at step 500, 24.3 at step 3\\,000. From surface points: 24.4 and 25.5\\,dB. 3.3 and 3.2 minutes",
     "s07_init", "500 22.6 24.4"),
    ("from random points: 22.6\\,dB at step 500, 24.3 at step 3\\,000. From surface points: 24.4 and 25.5\\,dB. 3.3 and 3.2 minutes",
     "s07_init", "3000 24.3 25.5 random: 3.3 min surface: 3.2 min"),
    ("41 splits at step 300, 83 splits and 4 clones at step 500", "s08_densify", "300 0 41 0 541 400 0 74 0 615 500 4 83 0 702"),
    ("10 splits and 8 clones at step 1\\,500; 976 splats in the end", "s08_densify", "1500 8 10 0 976"),
    ("Held-out PSNR 25.5\\,dB with 500 splats and 25.9\\,dB with 976; 3.2 and 5.8 minutes", "s08_densify",
     "held-out PSNR: 25.5 dB with 500 splats, 25.9 dB with 976 fitted in 3.2 and 5.8 min"),
    ("500 splats, 25.5\\,dB, 22.0\\,ms per image, 3.2 minutes", "s09_prune", "False False 500 25.5 22.0 3.2"),
    ("grown, 976 splats, 25.9\\,dB, 48.4\\,ms, 5.8 minutes", "s09_prune", "True False 976 25.9 48.4 5.8"),
    ("grown and pruned, 971 splats, 25.9\\,dB, 51.9\\,ms, 5.6 minutes", "s09_prune", "True True 971 25.9 51.9 5.6"),
    ("The truth's mean colour is (0.59, 0.60, 0.61). Sorted nearest first: (0.60, 0.60, 0.61), 25.9\\,dB, 10\\,\\% of pixels off by more than 0.1",
     "s10_order", "truth: mean colour [0.59 0.6 0.61] sorted front first: mean colour [0.6 0.6 0.61], PSNR 25.9 dB, pixels off by more than 0.1: 10%"),
    ("Sorted farthest first: (0.68, 0.68, 0.68), 13.3\\,dB, 46\\,\\%", "s10_order",
     "sorted back first: mean colour [0.68 0.68 0.68], PSNR 13.3 dB, pixels off by more than 0.1: 46%"),
    ("As logarithms: the smallest scale is 2.4\\,mm; held-out 24.4, 25.3 and 25.4\\,dB at steps 500, 1\\,500 and 2\\,500", "s11_linear",
     "smallest scale 2.4e-03 m step 500: held-out 24.4 dB step 1500: held-out 25.3 dB step 2500: held-out 25.4 dB"),
    ("As metres: 517 of the 1\\,500 scales are below zero, none is nan, the smallest in absolute value is $1.9 \\times 10^{-42}$; 24.2, 25.0 and 25.1\\,dB",
     "s11_linear", "517 of 1500 below zero, 0 nan, smallest |s| 1.9e-42 step 500: held-out 24.2 dB step 1500: held-out 25.0 dB step 2500: held-out 25.1 dB"),
    ("On the ring: 25.9\\,dB, the NeRF 24.9\\,dB. From above: 21.2\\,dB, the NeRF 11.7\\,dB", "s12_needles",
     "on the ring: PSNR 25.9 dB; chapter 9's NeRF 24.9 dB above: PSNR 21.2 dB; chapter 9's NeRF 11.7 dB"),
    ("Axis ratios: median 18.4, 66\\,\\% above 10, 40\\,\\% above 30, the largest 18\\,129", "s12_needles",
     "axis ratios: median 18.4, above 10: 66%, above 30: 40%, largest 18129"),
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


def test_derived_numbers():
    sys.path.insert(0, str(HERE / "steps"))
    import splats
    assert sum(p.numel() for p in splats.Splats([[0.0, 0, 0]] * 500).parameters()) == 7000
    assert round(63236 / 2800) == 23 and round(25.5 - 24.3, 1) == 1.2 and round(25.9 - 25.5, 1) == 0.4
    assert round(5.8 / 3.2, 1) == 1.8 and round(25.9 - 21.2, 1) == 4.7 and round(24.9 - 11.7, 1) == 13.2
    assert round(253 / 28) == 9 and round(3007488 / 3000) == 1002 and 976 - 971 == 5
    for text in ("15 times longer, while storing 23 times as many numbers", "the splats lose 4.7\\,dB and the NeRF 13.2\\,dB",
                 "with twice the splats and 1.8 times the fitting time", "Pruning removed 5 splats out of 976",
                 "500 splats take 28\\,kB and the NeRF 253\\,kB", "a thousand times more multiply-adds per pixel",
                 "surface initialisation is worth 1.2\\,dB over random points, densification 0.4\\,dB"):
        assert text in TEX, text


def test_figure_data():
    curves = table("curves.csv")
    assert (curves[1]["plain"], curves[1]["grown"]) == ("24.37", "22.47") and curves[4]["grown"] > curves[4]["plain"]
    assert curves[-1]["count"] == "971" and max(int(r["count"]) for r in curves) == 976
    ratios = {r["bin"]: int(r["count"]) for r in table("ratios.csv")}
    assert ratios["1--2"] == 12 and sum(ratios.values()) == 971
    assert sum(ratios[b] for b in ("16--32", "32--64", "64--128", "128+")) == 521 and ratios["128+"] == 71
    assert "12 are nearly round; 521 are more than 16 times longer than they are thick, and 71 more than 128 times" in TEX
