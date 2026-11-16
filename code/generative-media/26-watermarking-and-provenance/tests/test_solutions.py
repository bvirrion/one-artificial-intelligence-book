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
    (ROOT / "parts/generative-media/solutions/26-watermarking-and-provenance.tex")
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


def tail(t):
    return 0.5 * math.erfc(t / math.sqrt(2))


def test_by_hand():
    assert round(9.00 * math.sqrt(0.5), 2) == 6.36 and round(9.00 * math.sqrt(2), 2) == 12.73
    assert round(4.76**2, 2) == 22.66 and 4**2 == 16
    assert round(1 - 23.6 / 30, 3) == 0.213 and round(1 - 7.8 / 10, 2) == 0.22
    assert round(1 - 38.3 / 50, 2) == 0.23 and round(math.exp(-2.656), 3) == 0.070
    assert [round(112 * (4.76 / z) ** 2) for z in (3.86, 6.77, 9.37)] == [170, 55, 29]
    assert [round(z / c) for z, c in ((3.86, 0.059), (6.77, 0.165), (9.37, 0.403))] == [65, 41, 23]
    assert [round(200 * (4.76 / z) ** 2) for z in (9.00, 7.54, 6.03, 4.84, 3.75, 2.85, 2.09)] == [
        56, 80, 125, 193, 322, 558, 1037]
    assert round(1e-6 / 289, 11) == 3.46e-9 and tail(5.80) < 1e-6 / 289 < tail(5.78)
    assert round(tail(4.76) * 1e7, 1) == 9.7 and round(tail(5) * 1e7) == 3
    assert round(3.18, 2) == round(9.00 * math.sqrt(25 / 200), 2)
    for n in ("6.36", "12.73", "22.66", "0.213", "0.070", "= 170$ tokens", "55 tokens", "29 tokens",
              "65 points", "5.79", "3.46", "9.7", "1\\,037", "558", "322", "193", "125", "80",
              "0.165", "$+0.403$"):
        assert n in SOL, n


def test_from_outputs():
    assert "green share  50.4%" in out("s01_green_list") and "81.9%" in out("s01_green_list")
    assert "changed  23.6%  mean z  4.84  flagged  53" in out("s05_paraphrase")
    for phrase in ("Plain 50.4\\,\\%, marked 81.9\\,\\%", "36, 93 and 100", "Marked 9.00; plain 0.11",
                   "76 texts of 100", "3.75 and 2.85", "0.87 at 61.1\\,\\%"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_exercises():
    null = run("null_rate.py")
    for line in ("1600 windows of 25 tokens; mean z 0.07, sd 1.02",
                 "z > 1: 17.81% of windows, normal tail 15.87%",
                 "z > 2:  4.06% of windows, normal tail  2.28%",
                 "z > 3:  0.19% of windows, normal tail  0.13%"):
        assert line in null
    key = run("learn_key.py")
    for line in ("at least  1 times and more often marked:  6427, green  85.3%",
                 "at least  3 times and more often marked:  2402, green  93.0%",
                 "at least 10 times and more often marked:   757, green  94.8%"):
        assert line in key
    for n in ("17.81", "4.06", "0.19", "6\\,427", "85.3", "2\\,402", "93.0", "757", "94.8"):
        assert n in SOL, n
