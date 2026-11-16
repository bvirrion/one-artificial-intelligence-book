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
    (ROOT / "parts/generative-media/solutions/25-one-model-for-all-media.tex")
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
    assert round(0.853 * 77.7, 1) == 66.3 and round(0.903 * 22.3, 1) == 20.1
    assert round(20.3 / 7.0, 1) == 2.9 and round(36.9 / 13.5, 1) == 2.7
    assert 10 * 161.2 == 1612 and 10 * 7.0 == 70 and round(1612 / 70, 1) == 23.0 and 23**2 == 529
    assert (round(33.2 - 31.0, 1), round(89.8 - 85.0, 1), round(100.0 - 96.1, 1)) == (2.2, 4.8, 3.9)
    assert round(43.7 - 42.2, 1) == 1.5 and round(60.7 - 50.0, 1) == 10.7
    assert round(56.6 - 50.0, 1) == 6.6 and round(19.3 - 3.3, 1) == 16.0
    assert round(71.0 - 65.5, 1) == 5.5 and round(74.3 - 65.5, 1) == 8.8
    for n in ("66.3", "20.1", "2.9", "2.7", "1\\,612", "23.0", "530", "$+2.2$", "$+4.8$", "$+3.9$",
              "$+1.5$", "$+10.7$", "$+3.3$", "$+0.8$", "6.6 points", "16.0 points", "By 5.5"):
        assert n in SOL, n


def test_from_outputs():
    assert "first word  recogniser  90.3%  x  text model  22.3%  =   20.2%" in out("s02_compound")
    assert "cascade    13.5 ms" in out("s06_cost") and "shared     36.9 ms" in out("s06_cost")
    assert "cascade 'u'" in out("s07_debug")
    for phrase in ("prints 20.2", "56.6 on speech against 49.2 and 48.8", "13.5\\,ms",
                   "Images 74.3, speech 50.0", "14.2\\,\\%", "mean 57.8", "mean 56.6"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_exercises():
    lengths = run("by_length.py")
    for line in ("2 words   90 sentences  word error rate  15.0%  count right  84.4%",
                 "3 words  103 sentences  word error rate  11.0%  count right  64.1%",
                 "4 words  107 sentences  word error rate  16.1%  count right  80.4%"):
        assert line in lengths
    swap = run("swap.py")
    assert "[('lo', 16), ('vo', 10), ('ru', 10), ('po', 9)]" in swap
    assert "[('no', 15), ('yes', 11), ('two', 10), ('nous', 6)]" in swap
    for n in ("15.0", "84.4", "11.0", "64.1", "16.1", "80.4", "\\emph{lo} 16", "\\emph{no} 15"):
        assert n in SOL, n
