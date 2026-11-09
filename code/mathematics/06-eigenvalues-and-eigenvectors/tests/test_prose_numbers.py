"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/06-eigenvalues-and-eigenvectors.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("At step 277 it is $(0, 0)$", "s02_no_normalising", "step 277: v = [1.37546425e+154 2.22554791e+154], norm = inf, direction = [0. 0.]"),
    ("At step 553 it is NaN", "s02_no_normalising", "step 553: v = [inf inf], norm = inf, direction = [nan nan]"),
    ("about $10^{-15}$", "s03_normalise", "spread over 100 starts: [9.99200722e-16 1.66533454e-15]"),
    ("multiplies this vector by 3.618034", "s04_rayleigh", "Rayleigh quotient: 3.618034"),
    ("Measured 0.3829 against a predicted 0.3820", "s05_rate", "measured factor per step 0.3829"),
    ("0.5695 against 0.5688", "s05_rate", "measured factor per step 0.5695"),
    ("misses by nearly 2", "s06_columns", "[-1.7013  1.0515]"),
    ("returns 3, 1, 2", "s07_eigh_order", "eig on another matrix: [3. 1. 2.]"),
    ("takes over between steps 30 and 40", "s08_orthogonal_start", "step 40: Rayleigh 3.484292"),
    ("at an angle of exactly 30 degrees", "s10_rotation", "angle of the first, degrees: 30.0"),
    ("$10^{-21}$ of the first", "s12_power_of_a", "1.2625133380638432e-21"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
