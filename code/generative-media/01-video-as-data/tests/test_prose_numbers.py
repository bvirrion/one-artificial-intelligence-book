"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/01-video-as-data.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("almost 98\\,\\% of every frame repeats", "s02_difference", "97.7% of a frame repeats"),
    ("the first disc drifts 13 pixels each way in 31 frames", "s01_clip",
     "disc 0: centre (10.1, 8.2) -> (23.3, 21.3) in 31 frames"),
    ("our clip takes 98\\,304 bytes", "s01_clip", "as 8-bit values: 98304 bytes"),
    ("About 2\\,\\% of the pixels change", "s02_difference", "mean over the clip 0.023"),
    ("go from 0.023 to 0.171 a frame", "s03_shuffle", "changed pixels 0.171 a frame"),
    ("The difference costs 0.224 bits", "s04_entropy", "given the frame before: 0.224 bits"),
    ("about 24 thousand bits instead of 786 thousand", "s04_entropy", "786432 bits raw, about 24203"),
    ("off by 4.21 levels per value on average; moving its blocks first, by 0.79", "s06_compensate",
     "over the clip: 4.21 against 0.79"),
    ("The clip shrinks 5.8 times", "s07_gop", "98304 bytes raw, 17069 coded, 5.8x smaller"),
    ("12\\,288 of the 17\\,069 bytes", "s07_gop", "3072 164 155 173 182 164 155 182 3072"),
    ("to 23.29 levels at frame 31", "s08_drift", "17.76 23.29"),
    ("$(+0.427, +0.427)$ against a true $(+0.424, +0.424)$", "s09_flow", "mean flow (+0.427, +0.427)"),
    ("off by about 0.22 pixels", "s09_flow", "median error of one pixel 0.222"),
    ("Corners recover the motion: $(+0.435, +0.435)$", "s10_aperture", "corners           mean flow (+0.435, +0.435)"),
    ("the measured flow is $(+0.446, +0.003)$", "s10_aperture", "vertical edges    mean flow (+0.446, +0.003)"),
    ("At 20 it turns backwards at 2", "s11_wagon_wheel", "seen -36 deg -> -2.0 turns a second"),
    ("vanishes at frame 8", "s12_occlusion", "    8   14.00               0       -"),
    ("jumps 7 pixels in two frames", "s12_occlusion", "    9   15.25               4   17.50"),
    ("61\\,440 tokens", "s13_budget", "61440"),
    ("230\\,400 times those of BASE", "s13_budget", "3.77e+09 pairs, 230400x"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_arithmetic_in_the_prose():
    assert 4 * 3072 == 12288 and round(4.21 / 0.79) == 5
    assert round(0.224 / 0.941, 2) == 0.24  # "a quarter of the bits"
    assert 24 * 3 * 256 * 256 == 4_718_592  # "about 4.7 million values"
    assert round(1 - 17069 / 98304, 2) == 0.83 and round(98304 / 17069) == 6  # "a sixth of its bytes"
