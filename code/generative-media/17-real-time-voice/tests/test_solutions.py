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
    (ROOT / "parts/generative-media/solutions/17-real-time-voice.tex")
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
    assert round(0.033 / 0.835 * 100) == 4 and round(0.802 + 0.33, 2) == 1.13
    assert round(100 * 0.802 / 1.13) == 71 and "71" in SOL
    assert 100 + 350 + 80 + 60 == 590 and "590" in SOL
    assert round(0.852 - 0.831, 3) == 0.021 and round(0.831 / 0.2) == 4
    assert 200 // 4 == 50 and 20 * 16 == 320 and 50 * 16 == 800


@pytest.mark.reference
def test_exercise_scripts():
    text = run("aec_taps.py")
    for line in (" 200          20/20                0/20", " 800           0/20               20/20"):
        assert line in text
    text = run("smart_endpoint.py")
    for line in ("silence 200        cut off  50/200   mean wait 0.151 s",
                 "words, 200 or 800  cut off   1/200   mean wait 0.273 s   95th percentile 0.809 s"):
        assert line in text
    for n in ("0.151", "0.273", "0.809", "0.802"):
        assert n in SOL
