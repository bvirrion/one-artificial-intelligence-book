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
    (ROOT / "parts/generative-media/solutions/22-vision-inside-language-models.tex")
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
    assert 32 * 128 + 128 == 4224 and 8 * (128 + 128) == 2048 and 16 * 2048 == 32_768
    assert 4224 + 32_768 == 36_992 and "36\\,992" in SOL
    assert round(77.5 - 51.5, 1) == 26.0 and round(69.4 - 38.8, 1) == 30.6
    for n in ("26.0", "30.6", "84.9", "41.8", "40.3", "11.2", "9.6"):
        assert n in SOL


def test_problem_from_outputs():
    blind = (OUT / "s06_blind.txt").read_text(encoding="utf8")
    assert "53.4% sure with the image, 52.6% with a blank one" in blind
    assert "Colour 13.6, shape 26.7, size 55.8, \\emph{where} 10.2, relation 19.8" in SOL
    order = (OUT / "s08_wrong_order.txt").read_text(encoding="utf8")
    assert "0.81" in order and "72.6 against 69.4" in SOL
    tokens = (OUT / "s10_tokens.txt").read_text(encoding="utf8")
    assert "64 patch tokens" in tokens and "2.2 and 6.1 times" in SOL


@pytest.mark.reference
def test_exercises():
    prior = run("prior.py")
    for line in ("commonest 'yellow'  17.0%", "commonest 'cross'  25.5%", "commonest 'small'  55.8%",
                 "commonest 'centre'  36.9%", "commonest 'below'  25.4%", "commonest 'no'  93.9%",
                 "commonest 'two'  50.2%"):
        assert line in prior
    swap = run("swap_images.py")
    assert "other image  colour  18.0  shape  29.1  size  49.5  where  25.2  relation  23.0" in swap
    assert "count  42.5  mean  40.2" in swap
    for n in ("17.0", "25.5", "36.9", "93.9", "50.2", "40.2", "18.0", "49.5", "25.2", "23.0", "42.5"):
        assert n in SOL
