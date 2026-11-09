"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/06-linear-regression.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("overestimates by about 1\\,270 rentals", "s04_residuals", "-1270"),
    ("more than 22 rentals", "s12_collinear", "largest change in a test prediction 22"),
    ("A table of 730 rows", "s01_rentals", "days 730"),
    ("Temperature alone explains about a fifth", "s03_scores", "R2 0.212"),
    ("too high by 1\\,270", "s04_residuals", "-1270"),
    ("from $-1\\,270$ to $-400$", "s05_square", "-400"),
    ("from 0.212 to 0.241", "s05_square", "R2 0.241"),
    ("jumps to 0.830", "s06_more", "R2 0.830"),
    ("Rank 4 of 5", "s07_trap", "columns 5  rank 4"),
    ("too high at 0.50 by seven points", "s09_coverage", "nominal 0.50  measured 0.568"),
    ("slope moves by 292", "s10_corrupt", "slope   3322"),
    ("falls by 0.003", "s10_corrupt", "test R2 0.209"),
    ("Huber's slope moves by 87", "s10_corrupt", "slope   3276"),
    ("correlate at 0.9996", "s12_collinear", "correlation of temp and feel 0.9996"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_bootstrap_range_in_the_failure():
    text = subprocess.run([sys.executable, str(HERE / "figures/fig_all.py")], capture_output=True, text=True).stdout
    assert "range without 9628 12742 with -3849 20362" in text
    assert "0.0025" in text
    assert "9\\,628 to 12\\,742" in TEX and "$-3\\,849$ to 20\\,362" in TEX
