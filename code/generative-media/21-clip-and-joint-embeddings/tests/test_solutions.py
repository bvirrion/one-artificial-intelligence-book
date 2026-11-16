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
    (ROOT / "parts/generative-media/solutions/21-clip-and-joint-embeddings.tex")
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
    import math
    assert round(math.log(8), 3) == 2.079 and "2.079" in SOL
    assert round(math.log(1 + 127 * math.exp(-1 - 1 / 127)), 3) == 3.858 and "3.858" in SOL
    assert round(math.log(1 + 127 * math.exp(-2)), 3) == 2.901 and "2.901" in SOL
    assert round(math.log(128), 3) == 4.852 and 32_000 ** 2 > 1e9
    assert round(29.1 - 26.9, 1) == 2.2 and round(49.9 - 47.1, 1) == 2.8


@pytest.mark.reference
def test_exercises():
    ens = run("ensemble.py")
    assert "'a large {}'                  47.1%" in ens and "mean of the three             48.1%" in ens
    two = run("one_or_two.py")
    assert "1 object : 507 scenes, 95 captions, recall at 1  98.4%" in two
    assert "2 objects: 493 scenes, 286 captions, recall at 1  29.2%" in two
    for n in ("48.1", "98.4", "29.2", "95 captions", "286"):
        assert n in SOL
