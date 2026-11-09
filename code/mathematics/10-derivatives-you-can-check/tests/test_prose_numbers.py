"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/10-derivatives-you-can-check.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("the gap to 6 is $10^{-5}$", "s02_forward", "6.00000999"),
    ("$1.1\\times 10^{-11}$ at $h = 10^{-5}$", "s04_v_curve", "1e-05       4.207e-06       1.114e-11"),
    ("$1.8\\times 10^{-4}$ at $h = 10^{-13}$", "s04_v_curve", "1e-13       7.339e-04       1.788e-04"),
    ("$h^2/6\\cdot\\cos 1 = 9.0\\times 10^{-6}$", "s03_central", "9.005e-06"),
    ("the slope is exactly 0", "s05_too_small", "h = 1e-20: x + h == x? True   slope 0.000000"),
    ("At $10^{-16}$ one side vanishes", "s05_too_small", "h = 1e-16: x + h == x? True   slope 0.555112"),
    ("loses five digits at $x = 10^6$", "s06_why", "h =  6e-06: relative error 7.11e-06"),
    ("with a gap of 2.3", "s09_wrong_rule", "wrong    passes: False   gap 2.3e+00"),
    ("It passes at 1 and at 0", "s10_lying_check", "x =  1.0: wrong slope 3x passes? True"),
    ("It fails at 1.3 and $-0.7$", "s10_lying_check", "x = -0.7: wrong slope 3x passes? False"),
    ("In ten million continuous draws, none lands on it", "s12_kink", "exact zeros in ten million normal draws: 0"),
    ("and 38\\% do", "s12_kink", "3832172"),
    ("the median error is 0.02", "s13_float32", "1e-06       2.1e-02"),
    ("The bottom is near $5\\times 10^{-3}$", "s13_float32", "5e-03       5.0e-06"),
    ("about eight-fold for an expression at depth 6", "s14_sympy", "depth 6: expression    820 characters, derivative     6666"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
