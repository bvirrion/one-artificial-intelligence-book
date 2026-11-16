"""Every numerical answer in the solutions file, recomputed; the digits of exercise scripts carry the reference mark."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/06-project-tiny-clips-of-moving-shapes.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def test_exercises_by_hand():
    clip = 16 * 3 * 32 * 32
    assert clip == 49152 and 8192 * clip * 4 == 1610612736 and round(8192 * clip / 1e6) == 403
    assert round(8192 * 2048 * 4 / 1e6) == 67 and round(8192 * clip * 4 / (8192 * 2048 * 4)) == 24
    assert int(1.5 * 8192) == 12288 and round(12288 * clip * 4 / 1e9, 1) == 2.4 and 2 * 16 * 32 * 32 == 32768
    assert round(1 / 0.385, 1) == 2.6 and 3 * 0.75 == 2.25
    assert round(math.sqrt(0.27 * 0.73 / 512), 3) == 0.020 and round(0.287 - 0.268, 3) == 0.019
    assert round(117.5 / 512, 2) == 0.23 and round(math.sqrt(0.25 / 512), 3) == 0.022
    assert round(math.sqrt(2) * 0.022, 3) == 0.031 and round(math.sqrt(2) * 0.020, 3) == 0.028
    assert 1024 - 696 == 328 and round(0.533 - 0.510, 3) == 0.023 and round(0.275 - 0.254, 3) == 0.021
    for text in ("$8\\,192 \\cdot 49\\,152 \\cdot 4 = 1\\,610\\,612\\,736$", "$\\sqrt{0.27 \\cdot 0.73 / 512} = 0.020$",
                 "$\\sqrt{0.25/512} = 0.022$", "about 0.031", "$\\sqrt{2} \\cdot 0.020 = 0.028$", "the 328 objects"):
        assert text in SOL, text


def test_problem_by_hand():
    assert round(math.sqrt(0.275 * 0.725 / 512), 3) == 0.020 and round(0.525 / 0.0197) == 27
    assert round(math.sqrt(0.22 * 0.78 / 64), 3) == 0.052 and round(0.5 - 0.137, 3) == 0.363
    assert [round(x, 3) for x in (0.953 - 0.8, 0.5 - 0.384, 0.02 - 0.004, 0.883 - 0.8)] == [0.153, 0.116, 0.016, 0.083]
    assert round(0.275 / 0.031) == 9 and round(0.781 - 0.615, 2) == 0.17 and round(0.25 * 0.85, 2) == 0.21
    assert round((0.8 - 0.22) / 0.1 * 4000, -3) == 23000 and round(23200 / 10000 * 62, -1) == 140
    for text in ("27 standard errors", "$0.5 - 0.137 = 0.363$", "by 0.153, 0.116, 0.016 and 0.083",
                 "a factor of 9", "$0.25 \\cdot 0.85 = 0.21$", "about 23\\,000 more steps, some 140 minutes"):
        assert text in SOL, text


def test_solutions_quote_the_outputs():
    outs = {p.stem: p.read_text(encoding="utf8") for p in (HERE / "outputs").glob("*.txt")}
    assert "     8      0.391         5.91" in outs["s06_guidance"] and "weight 8, gives 0.391" in SOL
    assert "real clips with the captions shuffled: agreement 0.096" in outs["s07_bug"]
    assert "held-out captions, seen pair: 512 objects, 0.203" in outs["s09_held_out"] and "20.3\\,\\%" in SOL
    assert "0.0316" in outs["s05_sample"] and "0.0727" in outs["s05_sample"] and "0.0316 for the seen" in SOL


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("clean_rules.py")
    for line in ("kept: 38.5%", "same colour: 26.2%", "hidden: 23.6%", "touching: 20.4%", "early bounce: 12.2%"):
        assert line in out, line
    out = run("still_clips.py")
    assert "{'agreement': 0.051, 'track': 0.0, 'flicker': 0.0, 'returns': 0.0}" in out
    assert "a still object is read as moving: {'right': 512}" in out
    out = run("euler_steps.py")
    for line in ("    5      0.207   0.56    0.004", "   10      0.268   0.55    0.004",
                 "   20      0.275   0.56    0.004", "   40      0.287   0.55    0.004"):
        assert line in out, line
    out = run("object_order.py")
    assert "as written: agreement 0.275; first object 0.510, second 0.533" in out
    assert "   swapped: agreement 0.254; first object 0.521, second 0.506" in out
    out = run("speeds.py")
    assert " real: 1024 objects; speed 10/50/90 % 0.50 1.00 1.18; 0.0% below 0.25 px a frame" in out
    assert "model: 696 objects; speed 10/50/90 % 0.40 0.81 1.90; 1.9% below 0.25 px a frame" in out
    out = run("tiny_steps.py")
    for line in ("   50 steps: gap 1.000 with the right captions, 1.000 shuffled",
                 "  100 steps: gap 1.002 with the right captions, 1.000 shuffled",
                 "  300 steps: gap 1.005 with the right captions, 1.001 shuffled",
                 " 1000 steps: gap 1.016 with the right captions, 1.000 shuffled"):
        assert line in out, line
