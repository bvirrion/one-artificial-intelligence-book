"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/03-matrices-as-transformations.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("goes to $(6, 2.5)$", "s02_scale", "[6.  2.5]"),
    ("Thirty radians is 1\\,718.9 degrees", "s06_degrees", "30 radians is 1718.9 degrees"),
    ("a turn of $-81.1$ degrees", "s06_degrees", "turned by -81.1266"),
    ("turned by $-30$ degrees", "s07_rows", "F @ R turned by -30.0 degrees"),
    ("reflection's area came out as $-8$", "s08_area", "reflection       -8.0000"),
    ("an angle of 36.87 degrees", "s09_mystery", "36.8699"),
    ("about $3 \\times 10^{-17}$", "s12_almost", "det: 3.33"),
    ("entries of $6 \\times 10^{16}$", "s12_almost", "6.305039478318695e+16"),
    ("a few $10^{-16}$", "s13_inverse", "4.440892098500626e-16"),
    ("3\\,460 pixels landed on only 3\\,008 places", "s14_forward", "output pixels filled: 3008"),
    ("3\\,460 pixels landed", "s14_forward", "placed in the frame: 3460"),
    ("472 output pixels", "s14_forward", "holes inside the rotated square: 472"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_overwritten_count_is_the_difference():
    assert 3460 - 3008 == 452
    assert "452 were overwritten" in TEX
