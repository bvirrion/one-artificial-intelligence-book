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
    (ROOT / "parts/generative-media/solutions/24-multimodal-post-training.tex")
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


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_by_hand():
    assert 300 - 16 == 284 and round(100 * 284 / 300, 1) == 94.7 and round(100 * 16 / 300, 1) == 5.3
    assert round(81.0 - 49.7, 1) == 31.3 and round(99.0 - 54.7, 1) == 44.3
    assert (99.0 + 19.0) / 2 == 59.0 and (65.0 + 71.0) / 2 == 68.0 and (53.0 + 87.0) / 2 == 70.0
    assert 2 * 9.0 == 18.0 and 0.18 * 300 == 54 and 121 - 54 == 67
    assert round((62 * 98.4 + 76 * 81.6 + 162 * 74.1) / 300, 1) == 81.0
    assert round(59.0 - 35.7, 1) == 23.3 and round(76.3 - 59.0, 1) == 17.3
    assert round(76.3 - 35.7, 1) == 40.6 and round(99.0 - 86.3, 1) == 12.7
    for n in ("94.7", "5.3", "31.3", "44.3", "68.0", "18.0", "54", "67", "81.0", "23.3", "17.3",
              "40.6", "12.7", "69.3"):
        assert n in SOL


def test_from_outputs():
    assert "nnnnnnnnnnnn', 39), ('non', 7), ('nons]', 5)" in out("s05_dpo")
    assert "neither yes nor no: 66" in out("s05_dpo") and "neither yes nor no: 121" in out("s05_dpo")
    assert "step  60  recall  98.0%  invented  69.3%" in out("s08_overcorrect")
    assert "shape     76 questions  'yes'  81.6%" in out("s02_eager")
    assert "{2: 90, 3: 103, 4: 107}" in out("s10_audio_too")
    for phrase in ("\\emph{nnnnnnnnnnnn} 39 times", "66 of its 600", "$-0.872$", "$-9.099$",
                   "76.0 and 47.7", "70.4\\,\\% to 18.4", "2\\,491"):
        assert phrase in SOL


@pytest.mark.reference
def test_exercises():
    shares = run("shares.py")
    for line in ("dpo-balanced  'yes' by what the object shares: present  65.0%  colour  66.1%"
                 "  shape  25.0%  nothing  16.7%",
                 "eager         'yes' by what the object shares: present  99.0%  colour  98.4%"):
        assert line in shares
    words = run("rephrase.py")
    for line in ("does the image contain a {}?  'yes' to present   6.3%, to absent  10.3%;"
                 " neither 522",
                 "do you see a {}?              'yes' to present  86.3%, to absent  77.0%;"
                 " neither 73",
                 "neither 599", "neither 563"):
        assert line in words
    for n in ("66.1", "25.0", "16.7", "522", "6.3", "10.3", "86.3", "77.0", "73", "599", "563"):
        assert n in SOL
