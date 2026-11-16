"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the captions' figure claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "12-denoising-diffusion"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("with 363 to 502 points each where the data have 475 to 518", "s07_sample",
     "counts 449 442 474 502 468 363 461 436"),
    ("with 363 to 502 points each where the data have 475 to 518", "s07_sample",
     "counts 500 484 518 475 516 476 499 491"),
    ("with 4\\,\\% of its points on a cluster", "s08_no_t", "0 of 8 modes, on a cluster 0.041"),
    ("the variance moves from 2.011 to 1.986. By step 500 the variance is 1.08", "s01_forward",
     "step   50: mean (-0.004, -0.010), variance per axis 1.986"),
    ("the variance moves from 2.011 to 1.986. By step 500 the variance is 1.08", "s01_forward",
     "step  500: mean (+0.007, +0.014), variance per axis 1.076"),
    ("at step 250 the variance is 1.036 where the chain gives 1.533", "s02_closed_form",
     "theory 1.530, chain 1.533, one draw 1.539, slip 1.036"),
    ("The linear schedule spends 326 of its 1\\,000 steps there, the cosine one 64", "s03_snr",
     "share of steps below 0.01: 0.326"),
    ("The linear schedule spends 326 of its 1\\,000 steps there, the cosine one 64", "s03_snr",
     "share of steps below 0.01: 0.064"),
    ("At step 10 the posterior mean is 0.29 times $x_0$ plus 0.85 times $x_k$", "s04_posterior",
     "step  10: formula c0 x0 0.29455, ck 0.85273"),
    ("At step 500 it is 0.006 times $x_0$ plus 0.994 times $x_k$, and the variance, 0.010", "s04_posterior",
     "step 500: formula c0 x0 0.00614, ck 0.99411, variance 1.003e-02"),
    ("the loss is 1.92, close to 2", "s06_train", "steps     1-10: loss 1.915"),
    ("nearly all noise and the noise is nearly the point: 0.06", "s06_train", "steps 501-1000: loss 0.059"),
    ("90\\,\\% of the points within three standard deviations where the data have 99\\,\\%", "s07_sample",
     "8 of 8 modes, on a cluster 0.899"),
    ("90\\,\\% of the points within three standard deviations where the data have 99\\,\\%", "s07_sample",
     "8 of 8 modes, on a cluster 0.990"),
    ("its loss falls to 0.958", "s08_no_t", "not told: final loss 0.958"),
    ("a mean radius of 1.13 where the ring has 2", "s08_no_t", "mean radius 1.125"),
    ("worse than guessing zero, 3.20 against 2", "s08_no_t", "by band of steps 3.201"),
    ("radius 1.26 to 1.31", "s09_steps_seen", "after reaching step 900: mean radius 1.263"),
    ("radius 1.26 to 1.31", "s09_steps_seen", "after reaching step 500: mean radius 1.312"),
    ("the radius grows to 1.98 and the share on a cluster from 0.09 to 0.60", "s09_steps_seen",
     "step 300: mean radius 1.540, spread 1.420, on a cluster 0.085"),
    ("the radius grows to 1.98 and the share on a cluster from 0.09 to 0.60", "s09_steps_seen",
     "step  50: mean radius 1.983, spread 1.982, on a cluster 0.596"),
    ("The bound puts 2.96 of its 7.26 nats on steps 2 to 10", "s10_bound",
     "steps   2-  10: bound terms sum to 2.956 nats"),
    ("The bound puts 2.96 of its 7.26 nats on steps 2 to 10", "s10_bound",
     "all steps 2 to 1000: 7.263 nats per point; step 2 weighs 26.7 times step 1000"),
    ("eight modes and 94\\,\\% of its points on a cluster", "s11_targets", "v  : 8 of 8 modes, on a cluster 0.936"),
    ("with 75\\,\\% on a cluster and one cluster at 50 points where the others have 144 to 655", "s11_targets",
     "x0 : 7 of 8 modes, on a cluster 0.747, counts 534 655 279 366 50 144 557 403"),
    ("its largest coordinate was 2.08, inside the clamp of 2.5", "s11_targets", "x0 2.08"),
    ("x0 clamped at 2.5", "s11_targets", "x0 clamped at 2.5: 7 of 8 modes, on a cluster 0.747"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase.replace("x0 clamped at 2.5", "the clamp of 2.5") in TEX
    assert line in out(step)


def test_chi2_of_the_counts():
    def chi2(c):
        m = sum(c) / len(c)
        return sum((x - m) ** 2 / m for x in c)
    assert round(chi2([449, 442, 474, 502, 468, 363, 461, 436]), 1) == 25.7
    assert round(chi2([500, 484, 518, 475, 516, 476, 499, 491]), 1) == 3.9
    assert "$\\chi^2 = 25.7$ with seven degrees of freedom against 3.9 for true samples" in TEX


def test_snr_caption():
    rows = list(csv.DictReader((FIG / "snr.csv").open()))
    first = next(int(float(r["step"])) for r in rows if float(r["linear"]) < -4.605170)
    assert first == 675 and "passes below 0.01 at step 675" in TEX


def test_loss_caption():
    rows = [(float(r["step"]), float(r["told"]), float(r["blind"])) for r in csv.DictReader((FIG / "loss.csv").open())]
    assert round(rows[0][1], 2) == 1.73
    low = min(rows[:10], key=lambda r: r[1])
    assert round(low[1], 2) == 0.58 and 60 < low[0] < 80
    mid = max(rows[5:20], key=lambda r: r[1])
    assert round(mid[1], 2) == 1.12 and 200 < mid[0] < 280
    assert all(r[1] < 0.01 for r in rows if r[0] > 840) and rows[41][1] > 0.01
    assert all(r[2] > 2 for r in rows if r[0] < 160) and all(r[2] < 2 for r in rows if r[0] > 160)
    assert round(min(r[2] for r in rows), 2) >= 0.33
    assert "starts at 1.73, dips to 0.58 near step 70, rises to 1.12 between steps 200 and 280" in TEX
    assert "below 0.01 past step 840" in TEX and "worse than predicting zero up to step 160" in TEX
