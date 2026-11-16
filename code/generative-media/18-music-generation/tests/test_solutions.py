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
    (ROOT / "parts/generative-media/solutions/18-music-generation.tex")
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
    assert 3 * 18 + 2 == 56 and "56" in SOL
    assert 16 * 16000 / 1000 == 256 and round(256 / 0.96) == 267
    assert round(160 / 12.9, 1) == 12.4 and round(128 / 12.9) == 10 and 128 / 160 == 0.8
    assert 65600 // 400 == 164 and (4 * 164, 164 + 4) == (656, 168)
    assert round(2 ** (1 / 48), 4) == 1.0145 and round(20 * 1.0145 / 0.0145, -2) == 1400
    assert abs(440 * 2 ** ((84 - 69) / 12) - 1046.5) < 0.05
    assert math.log2(64) * 4 == 24


@pytest.mark.reference
def test_exercise_scripts():
    text = run("snap_grid.py")
    for line in ("mean error 0.61 semitones", "MIDI 48 (130.8 Hz): -1.49;  MIDI 84 (1046.5 Hz): -0.11",
                 "within a quarter semitone: 9 of 37"):
        assert line in text
    text = run("rvq_toy.py")
    for line in ("   2                 0.703                      0.709",
                 "   8                 0.048                      0.013"):
        assert line in text
    text = run("temperature.py")
    for line in ("        0.5        100.0%   98.0%   58.5%    92.0%       55.0%     199/200",
                 "        1.0         96.5%   80.0%   50.0%    69.0%       38.0%     197/200",
                 "        1.3         82.0%   56.0%   30.0%    47.0%       20.0%     197/200"):
        assert line in text
    text = run("ngrams.py")
    for line in (" 4,000 tunes                             40.1%                 35.8%",
                 "    20 tunes                             96.2%                  1.7%"):
        assert line in text
    for n in ("0.61", "1.49", "0.703", "0.013", "55.0", "40.1", "96.2", "1.7"):
        assert n in SOL
