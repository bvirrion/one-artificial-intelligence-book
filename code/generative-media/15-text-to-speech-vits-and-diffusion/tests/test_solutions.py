"""Every numerical answer in the solutions file, recomputed or checked against the outputs; the
digits of exercise scripts carry the reference mark."""

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join(
    (ROOT / "parts/generative-media/solutions/15-text-to-speech-vits-and-diffusion.tex")
    .read_text(encoding="utf8")
    .split()
)
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run(
        [sys.executable, str(HERE / "exercises" / script)],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=3600,
        cwd=HERE / "exercises",
    ).stdout


def test_by_hand():
    assert math.comb(9, 3) == 84 and "\\binom{9}{3} = 84" in SOL
    assert f"{math.comb(164, 19):.1e}" == "3.4e+24" and "3.4 \\times 10^{24}" in SOL
    assert 20 * 165 == 3300 and "3\\,300" in SOL
    assert round(1 / math.sqrt(1.5), 2) == 0.82
    assert round(0.391 - 0.020, 3) == 0.371 and round(0.371 / 96, 4) == 0.0039
    assert round(0.097 / 0.002) == 48


@pytest.mark.reference
def test_exercise_scripts():
    text = run("eta.py")
    for line in EXPECTED_ETA:
        assert line in text
    text = run("mas_durations.py")
    for line in EXPECTED_MAS:
        assert line in text
    for n in NUMBERS:
        assert n in SOL


EXPECTED_ETA = [
    "0.0    2.962 (2.69)    35.8%",
    "0.5    2.185 (1.99)    32.5%",
    "1.0    0.907 (0.83)    38.3%",
]
EXPECTED_MAS = [
    "vowel       356 tokens: mean error +1.74 frames, mean |error|  2.38",
    "consonant   382 tokens: mean error -2.02 frames, mean |error|  2.91",
    "silence     100 tokens: mean error -0.19 frames, mean |error|  1.71",
]
NUMBERS = ["2.69", "32.5", "0.83", "38.3", "1.74", "2.38", "2.02", "2.91", "1.71"]
