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
    (ROOT / "parts/generative-media/solutions/19-project-a-small-text-to-speech-model.tex")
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
    assert round(-22.6 - -30.8, 1) == 8.2 and "8.2\\,dB" in SOL
    assert round(24 * 0.8) == 19 and round(24 * 0.8 * 100, -2) == 1900
    assert round(1900 / 60) == 32 and "32 hours" in SOL
    assert round(2.8 - -2.6, 1) == 5.4 and "5.4 points" in SOL


def test_outputs_quoted():
    for step, line in (("s07_stages", "model's frames, no vocoder       38.3"),
                       ("s07_stages", "original log-mel -> vocoder      60.0"),
                       ("s09_bug_test", "round-trip WER  40.0%  pass"),
                       ("s10_limits", "the mean voice against S6's centroid: 0.572")):
        assert line in (OUT / f"{step}.txt").read_text(encoding="utf8")


@pytest.mark.reference
def test_exercises():
    rate = run("speaking_rate.py")
    for line in (" 0.60   100.8%    1.08", " 0.80    93.3%    1.44", " 1.00    38.3%    1.80",
                 " 1.25    55.8%    2.25", " 1.60   145.0%    2.87"):
        assert line in rate
    for n in ("100.8", "93.3", "55.8", "145.0", "1.08", "2.87"):
        assert n in SOL
    swap = run("small_swap.py")
    assert swap.count("round-trip WER 75.0%; the round trip alone: caught") == 2
    assert "75.0" in SOL
