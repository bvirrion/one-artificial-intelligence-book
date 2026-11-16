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
SOL = " ".join((ROOT / "parts/generative-media/solutions/11-project-a-small-vocoder.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def test_by_hand():
    se = [100 * math.sqrt(p * (1 - p) / 2040) for p in (0.701, 0.802)]
    assert [round(s, 2) for s in se] == [1.01, 0.88] and round(math.hypot(*se), 2) == 1.34
    assert round(0.5 * math.erfc(2 / 1.34 / math.sqrt(2)), 3) == 0.068  # about one in fifteen
    assert 8 * 64 * 160 == 81920 and f"{3 * 563315 * 81920 * 2.5e6:.2e}" == "3.46e+17"
    assert round(math.log(1e-10), 1) == -23.0 and round(4.02 / 3.20 - 1, 2) == 0.26
    assert round(160 / 128, 2) == 1.25 and 3 * 1.25 == 3.75
    assert round(1.62 / 1.643, 3) == 0.986  # the printed 0.987 is from unrounded values


@pytest.mark.reference
def test_exercise_scripts():
    text = run("floor_bug.py")
    assert "speech                   floor 1e-10       frame trip  2.86; wave trip 1.002, 1.78" in text
    assert "training's floor -44.9 dBFS, floor 1e-10 -44.7 dBFS" in text
    text = run("voices.py")
    assert "six training voices: log-mel error 1.64" in text and "R107    220.1" in text
    text = run("tone_levels.py")
    assert " 1000 Hz       -6.0       -27.6                             30.1%" in text
    for phrase in ("2.86 & 1.002, 1.78", "ratios of 0.88 to 1.06", "$-27.6$, 30.1\\,\\%"):
        assert phrase in SOL, phrase
