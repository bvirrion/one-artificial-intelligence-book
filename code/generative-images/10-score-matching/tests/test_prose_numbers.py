"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the fields caption's angles are recomputed from the figure's CSV."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "10-score-matching"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("which on the ring of eight clusters is 90\\,\\% of the square", "s01_true_score", "of its peak: 0.904"),
    ("put 51\\,\\% of their samples on the heavy one, and still 55\\,\\% after 100\\,000 steps", "s08_weights",
     "100000 steps: share on the left mode 0.547"),
    ("the share becomes 0.78", "s10_annealed", "annealed Langevin             : share on the left mode 0.779"),
    ("on 90.4\\,\\% of the square", "s01_true_score", "of its peak: 0.904"),
    ("is within 5\\,\\% of it near the clusters, and off by 32\\,\\%", "s02_explicit", "< 0.3: 0.049; 0.3 to 1: 0.321"),
    ("within 18\\,\\% of it near the data, against 5\\,\\% for regression on the truth; between clusters, 41\\,\\%",
     "s03_implicit", "< 0.3: 0.182; 0.3 to 1: 0.406"),
    ("16 against 18\\,\\% near the clusters, 41\\,\\% between them, 23\\,\\% far away", "s04_sliced",
     "< 0.3: 0.161; 0.3 to 1: 0.409; > 1: 0.229"),
    ("The exact trace takes 5.1\\,ms at $d = 2$ and 320 at $d = 128$", "s04_sliced", "exact trace                            5.1"
     "   14.3   56.2  320.0"),
    ("the sliced loss stays between 3.2 and 4.4\\,ms", "s04_sliced", "sliced                                 3.2"
     "    3.3    3.2    4.4"),
    ("to 18\\,\\% near the clusters at $\\sigma = 0.1$ and 13\\,\\% between them at $\\sigma = 0.3$", "s05_dsm",
     "sigma 0.3: error against the noisy data's score by distance: 0.196 0.130 0.128"),
    ("it is 53 to 90\\,\\% off", "s05_dsm", "against the clean score: 0.898 0.905 0.900"),
    ("the root mean square gap between target and true score is 138", "s06_small_sigma",
     "sigma 0.01: |target|   123.4, rms target minus true score   138.2; error by distance 0.998 0.994 0.988"),
    ("62 to 76\\,\\% at 0.03", "s06_small_sigma", "error by distance 0.764 0.753 0.618"),
    ("its counts per cluster run from 320 to 718, against 393 to 593", "s07_one_level",
     "learned score: modes 8, near a cluster 0.944, counts [320, 425, 496, 368, 425, 686, 338, 718]"),
    ("put 51.3\\,\\% on the heavy cluster after 100 steps and 54.7\\,\\% after 100\\,000", "s08_weights",
     "Langevin, exact score,    100 steps: share on the left mode 0.513"),
    ("10\\,\\% off against 29\\,\\%", "s09_levels", "one level only, sigma 0.05:          error by distance 0.099 0.289 0.178"),
    ("26 and 15\\,\\% against 29 and 18\\,\\%", "s09_levels", "noise-conditional at sigma 0.05: error by distance 0.286 0.264 0.152"),
    ("At $\\sigma = 3$ the error is 11 to 14\\,\\% everywhere", "s09_levels",
     "noise-conditional at sigma 3.00: error by distance 0.112 0.144 0.132"),
    ("moves the heavy mode's share from 0.499 to 0.779", "s10_annealed",
     "plain Langevin, smallest level: share on the left mode 0.499"),
    ("with counts from 387 to 546", "s10_annealed", "counts [497, 429, 433, 540, 546, 412, 387, 463]"),
    ("bring the median distance to the nearest training digit to 1.63", "s11_digits",
     "denoised, clamped to 0..1 : median distance to a training digit 1.630"),
    ("from $-1.91$ to 2.64", "s11_digits", "pixel range -1.91 to 2.64"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_fields_caption_angles():
    centres = [(2 * math.cos(k * math.pi / 4), 2 * math.sin(k * math.pi / 4)) for k in range(8)]
    bins = {"near": [], "mid": [], "far": []}
    for r in csv.DictReader((FIG / "fields.csv").open()):
        a = math.atan2(float(r["v_true"]), float(r["u_true"]))
        b = math.atan2(float(r["v_dsm"]), float(r["u_dsm"]))
        d = min(math.hypot(float(r["x"]) - p, float(r["y"]) - q) for p, q in centres)
        diff = abs((a - b + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi
        bins["near" if d < 0.3 else "mid" if d < 1 else "far"].append(diff)
    med = {k: sorted(v)[len(v) // 2] for k, v in bins.items()}
    assert (round(med["near"]), round(med["mid"]), round(med["far"])) == (5, 11, 6)
    assert round(max(bins["mid"])) == 93 and round(max(bins["far"])) == 148
    assert "$5^\\circ$ within 0.3 of a centre, $11^\\circ$ between 0.3 and 1, and $6^\\circ$" in TEX


def test_derived():
    assert round(0.02 * 0.05 ** 2 * 100, 4) == round(0.02 * 0.5 ** 2, 4)
