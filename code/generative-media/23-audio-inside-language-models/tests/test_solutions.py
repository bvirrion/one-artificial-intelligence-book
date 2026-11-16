"""Every numerical answer in the solutions file, recomputed or checked against the outputs; the
digits of exercise scripts carry the reference mark."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join(
    (ROOT / "parts/generative-media/solutions/23-audio-inside-language-models.tex")
    .read_text(encoding="utf8")
    .split()
)
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
OUT = HERE / "outputs"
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
    assert round(50 * 7.0) == 350 and round(50 * 20.3) == 1015 and round(50 * 161.2) == 8060
    assert 100 * 4 == 400 and 100 + 3 == 103 and 400 * 4 == 1600 and 400 + 3 == 403
    assert round(41.3 / 26.5, 1) == 1.6 and round(100 - 26.0, 1) == 74.0
    for n in ("1\\,015", "8\\,060", "103", "1\\,600", "403", "1.6 times", "74.0"):
        assert n in SOL


def test_problem_from_outputs():
    data = (OUT / "s06_data.txt").read_text(encoding="utf8")
    assert "first word  17.0%" in data and "17.0\\,\\%, as with 3\\,000, 16.3" in SOL
    cost = (OUT / "s10_cost.txt").read_text(encoding="utf8")
    assert "codec" in cost and "116.7" in SOL


@pytest.mark.reference
def test_exercises():
    k = run("k_sweep.py")
    for line in ("k = 16                      16 units  phoneme purity  45.2%  speaker purity  24.1%",
                 "k = 256                    256 units  phoneme purity  72.4%  speaker purity  34.4%",
                 "16.8 units a second", "22.9 units a second"):
        assert line in k
    probe = run("question_probe.py")
    assert "questions in the test set: 26.0%" in probe
    assert "units  question or not, from the last 0.4 s:  71.7%" in probe
    assert "codec  question or not, from the last 0.4 s:  73.0%" in probe
    for n in ("45.2", "72.4", "24.1", "34.4", "16.8", "22.9", "71.7", "73.0", "26.0"):
        assert n in SOL
