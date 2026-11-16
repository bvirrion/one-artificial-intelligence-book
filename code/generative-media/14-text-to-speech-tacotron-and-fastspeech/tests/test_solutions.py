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
    (ROOT / "parts/generative-media/solutions/14-text-to-speech-tacotron-and-fastspeech.tex")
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
    durations = [10, 8, 12, 8, 11, 6, 0, 8, 11, 0, 11, 12, 6, 11, 0, 7, 13, 8, 12, 11]
    assert sum(durations) == 165 and 165 // 3 == 55
    assert round(1 - math.exp(-0.01 / 0.08), 3) == 0.118 and "0.118" in SOL
    assert round(1 - math.exp(-0.25 / 0.08), 3) == 0.956 and "0.956" in SOL
    assert round(4.8**2) == 23
    assert round(0.0137 / 0.0025, 1) == 5.5


@pytest.mark.reference
def test_exercise_scripts():
    text = run("reduction.py")
    for line in (
        "    2            40.7                      122.1",
        "   16           243.3                      730.0",
    ):
        assert line in text
    text = run("one_to_many.py")
    assert (
        "same timing  one rendering 13.79 (detail 0.427), mean of ten 13.73 (detail 0.358)"
        in text
    )
    assert (
        "own timing   one rendering 13.92 (detail 0.478), mean of ten  9.72 (detail 0.148)"
        in text
    )
    assert "duration model 12.76 (detail 0.357)" in text
    for n in ("40.7", "243.3", "730.0", "13.79", "0.358", "9.72", "0.357"):
        assert n in SOL
