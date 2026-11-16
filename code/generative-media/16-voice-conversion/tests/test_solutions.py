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
    (ROOT / "parts/generative-media/solutions/16-voice-conversion.tex")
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
    assert round(math.log(32), 2) == 3.47 and "\\log 32 \\approx 3.47" in SOL
    assert round(math.exp(-0.55), 2) == 0.58 and round(math.exp(5)) == 148
    assert 10 * math.log2(16) == 40 and [25 * w for w in (1, 4, 16)] == [25, 100, 400]
    assert round((0.25 + 1 / 6) / 2, 3) == 0.208 and "20.8" in SOL
    assert round(0.90 / 0.95, 2) == 0.95 and round(2.26 * 0.947, 2) == 2.14


@pytest.mark.reference
def test_exercise_scripts():
    text = run("rate.py")
    for line in (
        "S2        mean length 2.26 s, quiet frames 23.3%",
        "S5        mean length 2.15 s, quiet frames 16.9%",
        "S2 as S5  mean length 2.26 s, quiet frames 23.4%",
    ):
        assert line in text
    text = run("one_shot.py")
    for line in ("1                   0.741   0.366    43.3%", "10                   0.806"):
        assert line in text
    for n in ("2.26", "2.15", "23.4", "16.9", "0.741", "0.802", "0.806", "43.3", "53.3"):
        assert n in SOL
