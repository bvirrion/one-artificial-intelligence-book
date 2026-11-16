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
SOL = " ".join((ROOT / "parts/generative-media/solutions/13-transformer-speech-recognition.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def test_by_hand():
    assert (1500 ** 2, 3000 ** 2, 750 ** 2) == (2_250_000, 9_000_000, 562_500)
    assert [4 * n / 1e6 for n in (9e6, 2.25e6, 562_500)] == [36.0, 9.0, 2.25]
    assert round(30 / 0.02) + 1 == 1501 and "1\\,501$ time tokens" in SOL
    assert round(21.7 * 22.7 / 2) == 246 and "246$ positions" in SOL
    assert round(math.exp(-0.145), 3) == 0.865 and round(0.865 ** 22, 2) == 0.04
    assert round(20 - 10 * (109.2 - 103.3) / (115.5 - 103.3), 1) == 15.2 and "15.2\\,dB" in SOL
    assert round(30 - 10 * (100.2 - 95.7) / (100.3 - 95.7), 1) == 20.2 and "20.2\\,dB" in SOL
    assert 38583 - 2411 == 36172 and round(100 * 36172 / 38583) == 94
    assert 685598 - 39360 - 335520 - 304512 == 6206 and round(100 * (685598 / 607251 - 1)) == 13


@pytest.mark.reference
def test_exercise_scripts():
    text = run("beam.py")
    assert "training words  greedy WER  58.1%   beam of 4  53.8%" in text
    assert "new words       greedy WER  91.1%   beam of 4  88.6%" in text
    text = run("mask_width.py")
    for line in ("width  0: WER  50.1%", "width  4: WER  49.4%", "width  8: WER  56.4%", "width 16: WER  82.0%"):
        assert line in text, line
    text = run("vad_margin.py")
    assert "  10 dB                 0%               100%               100%                98%" in text
    for phrase in ("greedy 58.1\\,\\%, beam 53.8\\,\\%", "50.1, 49.4, 56.4 and 82.0", "drops 2\\,\\% of the speech"):
        assert phrase in SOL, phrase
