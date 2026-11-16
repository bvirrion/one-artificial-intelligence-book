"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "20-u-nets-and-diffusion-transformers"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the error is 0.35 and half of it is layout", "s01_needs",
     "95  6.07e-05        0.1706        0.1815          0.52"),
    ("from step 25 on, nine tenths of what is left is detail", "s01_needs",
     "25  1.12e+00        0.0052        0.0464          0.90"),
    ("the skips cost 11\\,520 parameters", "s02_down_up", "skips=True: 128,433 parameters"),
    ("the skips cost 11\\,520 parameters", "s02_down_up", "skips=False: 116,913 parameters"),
    ("the losses are 0.343 and 0.342", "s03_no_skip",
     "tiny-skips       0.4394   0.1899   0.1569   0.2668   0.3433"),
    ("its loss is 0.958 against 0.439", "s03_no_skip",
     "tiny-no-skips    0.9576   0.7260   0.3555   0.2839   0.3421"),
    ("0.408 against 0.439", "s04_time",
     "tiny-time-channel    0.4076   0.1919   0.1644   0.2740   0.3453"),
    ("its mean size is 0.28 near $t = 0$ and 0.26 near $t = 1$, and 0.12 at $t = 0.25$",
     "s05_film", " 0.03         0.284         0.205  -0.23 to +0.86"),
    ("and 0.12 at $t = 0.25$", "s05_film", " 0.25         0.122"),
    ("the scales run from $-0.67$ to $+0.11$", "s05_film", "0.97         0.264         0.147  -0.67 to +0.11"),
    ("an error of 0.99 on values between 0 and 1", "s06_patches",
     "wrong order    : round trip error 0.000 on Fashion-MNIST, 0.992 on 3 channels"),
    ("the DiT's loss is 0.261 against the U-Net's 0.229", "s07_dit",
     "loss per 1,000 steps: 0.381 0.301 0.289 0.280 0.270 0.261"),
    ("its samples score 416.5 against 158.8, with a class gap of 0.426", "s07_dit",
     "Frechet 416.523, class gap 0.426"),
    ("332\\,944 parameters on 49 tokens", "s07_dit", "332,944 parameters, 49 tokens"),
    ("0.390 against 0.381 in the first thousand and 0.270 against 0.261 in the last", "s08_zero",
     "loss per 1,000 steps: 0.390 0.315 0.298 0.289 0.283 0.270"),
    ("Its samples score 456.1 against 416.5", "s08_zero", "Frechet 456.122"),
    ("grew to a mean size of 0.010", "s08_zero", "mean |w| 0.0102"),
    ("the random one ends at 0.063", "s08_zero", "mean |w| 0.0626"),
    ("0.67 GFLOP a step against 2.13", "s09_patch_size", "0.67 GFLOP per step of 32, last loss 0.286"),
    ("their samples score 452.8 against 416.5", "s09_patch_size", "Frechet 452.757"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_loss_caption():
    r = rows("loss_t.csv")
    for x in r[6:]:  # above step 60 the three curves coincide
        values = [float(x[k]) for k in ("skips", "noskips", "channel")]
        assert max(values) - min(values) < 0.01
    assert float(r[0]["noskips"]) > 2 * float(r[0]["skips"])


EQUAL = [
    ("427.5 and 416.5", "12.6 TFLOP  U-Net 2,000             : Frechet 427.529"),
    ("427.5 and 416.5", "12.8 TFLOP  transformer 6,000       : Frechet 416.523"),
    ("158.8 and 177.7", "37.8 TFLOP  U-Net 6,000             : Frechet 158.793, class gap 0.240"),
    ("158.8 and 177.7", "37.6 TFLOP  transformer 17,700      : Frechet 177.730, class gap 0.275"),
]


@pytest.mark.parametrize("phrase,line", EQUAL)
def test_equal_compute(phrase, line):
    assert phrase in TEX
    assert line in out("s10_equal_compute")


def test_compute_csv():
    unet, dit = rows("compute_unet.csv"), rows("compute_dit.csv")
    assert [round(float(r["frechet"]), 1) for r in unet] == [427.5, 158.8]
    assert [round(float(r["frechet"]), 1) for r in dit] == [416.5, 177.7]
    assert max(float(r["frechet"]) for r in unet + dit) < 470  # the chart's ymax
