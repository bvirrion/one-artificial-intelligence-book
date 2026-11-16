"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "07-generative-adversarial-networks"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("samples of mean 1.49 and spread 0.49", "s01_1d", "step  500: samples mean  1.49 sd 0.49; D on real 0.50, on generated 0.50"),
    ("the classifier says 0.464 and the formula 0.455", "s02_optimal", "x =  0.5: D 0.464, p / (p + q) 0.455"),
    ("within 0.014 of $p/(p+q)$", "s02_optimal", "on [-3, 3]: 0.014"),
    ("The value at the optimum, $-0.2475$, is $2 \\times 0.5694 - 1.3863$", "s03_js",
     "V(D*, G) = -0.2475;  2 JS(p, q) - log 4 = -0.2475  (JS = 0.5694)"),
    ("The trained classifier reaches $-0.2508$", "s03_js", "estimate from samples: -0.2508"),
    ("the minimax gradient falls from 0.617 to 0.00002, and the non-saturating one from 2.612 to 0.135", "s04_saturate",
     "N(-6.0, 1)         0.00009                 0.00002          0.13470"),
    ("does not move from $-6.00$ in 2\\,000 steps; the non-saturating one is at 1.50 after 500", "s05_nonsat",
     "SGD  non-saturating: generator mean every 500 steps  1.50  1.50  1.50  1.49"),
    ("moves the minimax generator 0.08 and then stops", "s05_nonsat", "-5.95 -5.92 -5.92 -5.92"),
    ("the non-saturating one walks 2.9 units toward the target", "s05_nonsat", "-5.67 -4.77 -3.85 -3.11"),
    ("The discriminator's loss stays between 0.403 and 0.430, the generator's wanders between 1.947 and 2.591",
     "s06_ring", "step  4500: D loss 0.404, G loss 1.947, modes [0]"),
    ("1.355 to 1.373 for the discriminator", "s06_ring", "step 10500: D loss 1.373, G loss 0.733"),
    ("0.724 to 0.736 for the generator", "s06_ring", "step  3000: D loss 1.364, G loss 0.724"),
    ("covers 7 clusters at step 1\\,500 and all 8 after", "s07_steps", "rate 1e-03, 1 D steps per G step: modes covered every 1,500 steps 7 8 8 8"),
    ("the fast generator then holds 2 clusters, and the slow one still 1", "s07_steps",
     "rate 1e-03, 5 D steps per G step: modes covered every 1,500 steps 2 2 2 2"),
    ("237\\,345 parameters for the generator, 36\\,641", "s08_dcgan", "generator 237345 parameters, discriminator 36641"),
    ("1.26 to 1.70 with $k = 3$, and 1.16 to 1.66 with $k = 4$", "s09_checker",
     "untrained, kernel 4, stride 2: pattern 1.660 1.162 1.518"),
    ("its pattern is 1.05 to 1.08", "s09_checker", "untrained, resize + conv     : pattern 1.063 1.078 1.048"),
    ("Our trained DCGAN shows none, 1.018", "s09_checker", "trained DCGAN (kernel 4)     : pattern 1.018"),
    ("the Frechet distance falls from 342.4 to 164.5, and the reader is sure of 17.6 then 31.8", "s10_losses",
     "4000   0.611   1.537         0.318    164.53"),
    ("also 1.919 at step 2\\,500 and 3.264 at step 1\\,500", "s10_losses", "1500   0.480   3.264         0.226    265.26"),
    ("median distance to their nearest training image is 5.60 against 3.43", "s11_copy",
     "samples 5.60, test images 3.43, ratio 1.634"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    assert round(0.61658 / 0.00002, -4) == 30000 and round(2.61218 / 0.13470) == 19
    assert round(-5.92 - -6.0, 2) == 0.08 and round(-3.11 - -6.0, 1) == 2.9
    assert f"{2 * 0.5694 - math.log(4):.4f}" == "-0.2475" and f"{math.log(4):.3f}" == "1.386"
    assert round(237345 / 36641) == 6 and f"{math.log(2):.3f}" == "0.693"
    lin = 64 * 64 * 49 + 64 * 49
    assert round(100 * lin / 237345) == 86 and "86\\,\\% of them in the first linear layer" in TEX


def ring_counts(name):
    rows = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(open(FIG / f"{name}.csv"))]
    counts, off = [0] * 8, 0
    for x, y in rows:
        d = [math.hypot(x - 2 * math.cos(k * math.pi / 4), y - 2 * math.sin(k * math.pi / 4)) for k in range(8)]
        k = min(range(8), key=d.__getitem__)
        counts[k] += d[k] <= 0.3
        off += d[k] > 0.3
    return counts, off


def test_ring_caption_counts():
    assert "487 of its 500 samples on cluster 0" in TEX and "about half its samples between clusters" in TEX
    assert ring_counts("ring_relu_3000")[0][0] == 487 and ring_counts("ring_relu_12000")[0] == [500] + [0] * 7
    off = ring_counts("ring_tanh_500")[1]
    assert 0.4 < off / 500 < 0.6 and all(c > 0 for c in ring_counts("ring_tanh_3000")[0])
