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
    (ROOT / "parts/generative-media/solutions/28-project-a-tiny-vision-language-model.tex")
    .read_text(encoding="utf8")
    .split()
)
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
OUT = HERE / "outputs"
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
WITH = {"colour": 98.3, "shape": 43.3, "size": 98.3, "where": 43.8, "relation": 31.1,
        "exists": 66.1, "count": 83.5, "mean": 66.3}
BLANK = {"colour": 16.9, "shape": 26.4, "size": 54.5, "where": 10.7, "relation": 21.5,
         "exists": 46.9, "count": 44.5, "mean": 31.6}


def run(script):
    command = [sys.executable, str(HERE / "exercises" / script)]
    return subprocess.run(command, capture_output=True, text=True, env=ENV, timeout=3600,
                          cwd=HERE / "exercises").stdout


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_by_hand():
    gaps = {k: round(WITH[k] - BLANK[k], 1) for k in WITH}
    assert gaps == {"colour": 81.4, "shape": 16.9, "size": 43.8, "where": 33.1,
                    "relation": 9.6, "exists": 19.2, "count": 39.0, "mean": 34.7}
    assert 4224 + 32768 == 36992 and round(100 * 36992 / 942848, 2) == 3.92
    assert round(99.4 - 60.1, 1) == 39.3 and round(100 * (361 + 168) / 800, 1) == 66.1
    assert round(100 - 44.8, 1) == 55.2
    for n in ("81.4", "16.9", "43.8", "33.1", "9.6", "19.2", "39.0", "34.7", "36\\,992",
              "3.92", "39.3", "66.1", "55.2"):
        assert n in SOL, n


def test_from_outputs():
    s07 = out("s07_bug")
    assert "  with image  colour  98.3  shape  43.3  size  98.3  where  43.8" in s07
    assert "  blank image colour  16.9  shape  26.4  size  54.5  where  10.7" in s07
    assert "              relation  21.5  exists  46.9  count  44.5  mean  31.6" in s07
    assert "4 of 7 rows pass" in out("s06_accept") and "0.81 >=   0.79" in out("s06_accept")
    assert "projector 4,224" in out("s03_model") and "32,768" in out("s03_model")
    assert "assistant 942,848" in out("s03_model")
    assert "70.7% of 270" in out("s08_bug_test") and "red  42.9%" in out("s09_injection")
    assert "{'one': 1, 'two': 162}" in out("s10_limits")
    for phrase in ("0.81; the bar is 0.79", "66.35; fail", "50.92; fail", "34.73 points",
                   "55.20\\,\\%; fail", "4 of 7.", "40.2 with and 40.2 without",
                   "42.9\\,\\%", "9.8\\,\\%", "60.1\\,\\%", "23.3\\,\\%", "two in 162 of 163"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_exercises():
    shapes = run("shape_errors.py")
    for line in ("blue    triangle   55 asked; said cross 33, disc 20, square 2",
                 "green   cross      52 asked; said disc 30, triangle 20, square 2",
                 "red     disc       45 asked; said triangle 32, square 8, cross 5",
                 "yellow  square     46 asked; said triangle 26, disc 20"):
        assert line in shapes
    yes = run("yes_and_no.py")
    assert "true answer yes  425 questions, 361 right (84.9%)" in yes
    assert "true answer no   375 questions, 168 right (44.8%)" in yes
    for n in ("cross 33 times, disc 20 and square 2 of 55", "361 of 425", "168 of 375"):
        assert n in SOL, n
