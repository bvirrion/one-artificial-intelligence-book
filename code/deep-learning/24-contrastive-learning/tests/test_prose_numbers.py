"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
import struct
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "24-contrastive-learning"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("reads eight classes of generated textures at 45.8\\,\\% through a linear probe, against 26.8\\,\\%",
     "s05_probe", "untrained encoder         0.458"),
    ("26.8", "s05_probe", "pixels                    0.268"),
    ("it reads 83.8\\,\\%", "s05_probe", "contrastive, 1,000 steps  0.838"),
    ("the same network reads 96.6\\,\\%", "s07_supervised", "all augmentations: probe 0.966"),
    ("a far better loss, 1.36 against 3.37, and reads 28.3\\,\\%", "s06_shortcut", "loss 1.362, probe 0.283"),
    ("3.37", "s04_train", "last step 3.3720"),
    ("51.4\\,\\% is a coin toss", "s01_views", "own view the closer: 51.4% of 1,000 images"),
    ("the mean cosine is 0.012 against $-0.008$", "s01_views", "two views of one image:      mean cosine  0.012"),
    ("$-0.008$", "s01_views", "views of two images:         mean cosine -0.008"),
    ("every view is at a cosine of 0.999 or more from every other", "s02_matrix", "    3   1.000  0.999"),
    ("The two forms agree to six digits", "s03_infonce", "8 random rows: 2.419046, by hand 2.419046"),
    ("5.5413 for $N = 128$", "s03_infonce", "ln(2N - 1) = 5.5413"),
    ("within $2 \\times 10^{-4}$", "s03_infonce", "untrained network: 5.5411"),
    ("so the loss starts at 8.72", "s03_infonce", "temperature 0.05: 256 random rows 8.7234"),
    ("to 5.124 on average over steps 226 to 250, and then faster, to 3.150", "s04_train", " 250   5.124"),
    ("3.150", "s04_train", "1000   3.150"),
    ("then passes it after 400 steps", "s05_probe", "400: 0.474"),
    ("but first down to 24.2\\,\\% at step 100", "s05_probe", "100: 0.242"),
    ("The loss ends at 1.362 against 3.372, and the probe beats the pixels, 28.3 against 26.8\\,\\%",
     "s06_shortcut", "pixels:                      probe 0.268"),
    ("3.372", "s04_train", "first step 5.5410, last step 3.3720"),
    ("96.6 against 93.8\\,\\%", "s07_supervised", "positions only   : probe 0.938"),
    ("the probe reads 22.0 and 23.3\\,\\%", "s08_temperature",
     "        1.0              5.541   0.220         1.000                      1107.7"),
    ("23.3", "s08_temperature", "        5.0              5.540   0.233         1.000                       733.7"),
    ("a length of 1\\,107.7 and 733.7, against 0.6 at $\\tau = 0.2$", "s08_temperature",
     "        0.2              3.150   0.838         0.017                         0.6"),
    ("a probe of 79.7\\,\\%", "s08_temperature", "       0.05              2.705   0.797"),
    ("Before the head 83.8\\,\\%, after it 85.3\\,\\%, and 85.2\\,\\% with no head at all", "s09_head",
     "probe on the head's output:    0.853"),
    ("85.2", "s09_head", "trained without a head, probe on the encoder:       0.852"),
    ("forgets colour: 26.5\\,\\%", "s10_sameness", "place_reorder               0.955   0.265"),
    ("the shape probe reads 79.0\\,\\% against the untrained encoder's 61.6\\,\\%", "s10_sameness",
     "place                       0.790   1.000"),
    ("61.6", "s10_sameness", "untrained encoder           0.616   0.990"),
    ("the shape probe falls to 90.0\\,\\%", "s10_sameness", "place_reorder_zoom          0.900   0.324"),
    ("83.8 against 83.9\\,\\%", "s11_turns", "textures, no turns:                    probe 0.839"),
    ("the same 369 of 397 test digits", "s11_turns", "digits, nudge:                         probe 0.929, 369 of 397"),
    ("369 of 397", "s11_turns", "digits, untrained encoder:             probe 0.929, 369 of 397"),
    ("the probe falls to 67.5\\,\\%, 268 of 397", "s11_turns", "probe 0.675, 268 of 397"),
    ("has a cosine of 1.0000", "s12_collapse", "smallest similarity 1.0000"),
    ("by at most $1.1 \\times 10^{-3}$", "s12_collapse", "largest spread across images 1.11e-03"),
    ("reads 29.7\\,\\%", "s12_collapse", "probe 0.297"),
    ("The loss reaches $-1/\\tau = -5$", "s12_collapse", "loss after 300 steps -5.0000"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert round(math.log(255), 4) == 5.5413 and round(math.log(63), 3) == 4.143
    assert round(100 * math.exp(-3.15)) == 4 and "$e^{-3.15} \\approx 4\\,\\%$" in TEX
    assert round(100 / 255, 1) == 0.4 and "uniform $0.4\\,\\%$" in TEX
    assert round(math.exp(5)) == 148 and round(math.e, 1) == 2.7
    assert round(1 / math.sqrt(64), 3) == 0.125
    assert round(0.2 * 16.31, 2) == 3.26
    assert round(math.log(255) - 5.124, 1) == 0.4 and round(5.124 - 3.150) == 2
    assert "falls 0.4 nats in 250 steps, then 2 nats in the next 750" in TEX


def test_the_loss_and_probe_csvs_are_the_printed_run():
    with (FIG / "loss.csv").open(encoding="utf8") as f:
        loss = {int(r["step"]): r["loss"] for r in csv.DictReader(f)}
    for line in out("s04_train").splitlines()[2:8]:
        step, value = line.split()
        assert loss[int(step)] == value
    with (FIG / "probe.csv").open(encoding="utf8") as f:
        probe = {int(r["step"]): r["probe"] for r in csv.DictReader(f)}
    printed = " ".join(out("s05_probe").splitlines()[6:]).replace(":", "").split()
    assert {int(s): a for s, a in zip(printed[::2], printed[1::2], strict=True)} == probe


def png_size(path):
    with path.open("rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_the_views_grid_holds_eight_classes_and_three_rows():
    tile = 32 * 3 + 4
    assert png_size(FIG / "views.png") == (8 * tile - 4, 3 * tile - 4)

