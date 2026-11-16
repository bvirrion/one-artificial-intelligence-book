"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/02-temporal-attention.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("99\\,\\% of them pass", "s01_frames_alone", "data 100%, samples 99%"),
    ("miss a straight path by 0.19 pixels", "s02_track_metric", "data: track error quartiles  0.14  0.19"),
    ("Shuffled frames miss it by 2.09 pixels", "s02_track_metric", "1.87  2.09  2.23"),
    ("the frame model's clips by 2.81", "s02_track_metric", "2.45  2.81  3.19"),
    ("from 2.81 pixels to 0.81", "s05_train_joint", "scratch: track error quartiles  0.56  0.81  1.54"),
    ("88\\,\\% are one filled square", "s05_train_joint", "1.54 px;  88% square frames"),
    ("off by more than 1.54 pixels", "s05_train_joint", "0.56  0.81  1.54"),
    ("off by up to 1.18", "s06_zero_init", "zero_init=False: max |video model - image model| = 1.18e+00"),
    ("140\\,803 parameters", None, None),
    ("At zero the block returns its input exactly", "s04_temporal_layer", "max |out - in| = 0.0"),
    ("the difference, $2.4 \\times 10^{-7}$", "s04_temporal_layer", "max difference 2.4e-07"),
    ("its median is 1.17 pixels with 97\\,\\% clean frames", "s07_inflate", "1.17   97%"),
    ("The model from scratch is at 1.08 by then, but only 39\\,\\%", "s07_inflate", "1.08   39%"),
    ("0.79 pixels and 93\\,\\% from scratch, 0.97 and 96\\,\\% inflated", "s07_inflate",
     " 1500 |   0.79   93%      0.97   96%"),
    ("only 55\\,\\% of its frames", "s07_inflate", "inf   55%"),
    ("after 250 steps the model is at 2.41 pixels, and after 500 at 2.05", "s07_inflate", "2.41   93%"),
    ("a track error of 0.19, as good as the data's", "s07_inflate", "    0 |   0.19    0%"),
    ("the saving is a factor of 7.1", "s09_cost", "7.1"),
    ("4.3 billion scores", "s09_cost", "4,294,967,296"),
    ("changes little (1.15 to 0.97 pixels at the median)", "s08_no_position", "0.76  1.15  2.57"),
    ("changes little (1.15 to 0.97 pixels at the median)", "s08_no_position", "0.66  0.97  1.77"),
    ("off by 2.38 pixels as sampled and by 1.33 once reordered", "s08_no_position", "1.73  2.38  2.96"),
    ("off by 2.38 pixels as sampled and by 1.33 once reordered", "s08_no_position", "0.95  1.33  1.78"),
    ("frame 1 lands 2.57 pixels from them at the median, against 1.00 in the data", "s10_first_frame",
     "frame 0 to frame 1: 2.57 px"),
    ("against 1.00 in the data", "s10_first_frame", "frame 0 to frame 1: 1.00 px"),
    ("by 1.54 pixels, twice", "s10_first_frame", "replacement: track error quartiles  0.98  1.54"),
    ("5.14 pixels from the given square", "s11_guidance", "given square to frame 0: 5.14 px"),
    ("starts 0.16 pixels away", "s11_guidance", "given square to frame 0: 0.16 px"),
    ("off a straight path by 0.49 pixels", "s11_guidance", "0.36  0.49  0.61"),
    ("0.03 and 0.48", "s11_guidance", "0.42  0.48  0.57 px;  99% square frames"),
    ("2.9 against 3.4", "s11_guidance", "3.4 directions of 8"),
    ("gives 5.4 because", "s11_guidance", "5.4 directions of 8"),
    ("narrows it to 2.9 while making the frames cleaner, 99\\,\\% square", "s11_guidance",
     "2.9 directions of 8"),
    ("fewer clean frames (69\\,\\%)", "s12_longer", "1.44   inf px;  69% square frames"),
    ("off a straight path by 1.44 pixels", "s12_longer", "1.16  1.44"),
    ("0.88 and 0.79; together they are not one path", "s12_longer", "0.68  0.88"),
    ("0.88 and 0.79; together they are not one path", "s12_longer", "0.64  0.79  1.09"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    if step is not None:
        assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_arithmetic_in_the_prose():
    assert 4 * (32 * 32 + 32) + 2 * 32 == 4288 and 3 * 4288 == 12_864
    assert round(12_864 / (140_803 + 12_864), 3) == 0.084
    assert (64 * 64) ** 2 == 16_777_216 and (64 * 1024) ** 2 == 4_294_967_296
    assert round(13.4 / 2.9, 1) == 4.6 and round(101.1 / 13.4, 1) == 7.5 and round(3.9 / 1.9, 1) == 2.1
    assert round((140_803 + 12_864) / 12_864) == 12  # "training a twelfth of the parameters"
