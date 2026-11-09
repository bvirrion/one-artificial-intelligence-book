"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/01-numbers-on-a-computer.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Going up from $k = 1$ you get 15.40", "s09_sum_up_down", "k going up:   15.403683"),
    ("you get 16.69", "s09_sum_up_down", "k going down: 16.686031"),
    ("The true sum is 16.695", "s09_sum_up_down", "true sum:     16.69531136"),
    ("127 + 1 is $-128$, and 3 $-$ 5 is 254", "s02_integer_limits", "3 - 5 in uint8: [254]"),
    ("prints the \\texttt{OverflowError} above", "s03_out_of_bounds", "OverflowError: Python integer 300 out of bounds"),
    ("At $10^{8}$ the nearest \\texttt{float32} values are 8 apart", "s06_gaps", "1e+08                 8"),
    ("At $10^{16}$ they are a billion apart", "s06_gaps", "1e+16         1.074e+09"),
    ("the results run 0, 0, 2, 4, 4", "s07_absorption", "(1e16 + 5.0) - 1e16 = 4.0"),
    ("reaches $2^{24} = 16\\,777\\,216$ and stays there", "s08_stuck_counter", "at 16777216"),
    ("From $k = 2^{21}$ on, nothing changes", "s10_where_it_stops", "changes nothing: 2097152"),
    ("printed error is smaller, 1.29", "s11_error_bound", "error 1.2916"),
    ("15.40 when the true partial sum is 15.13", "s10_where_it_stops", "true partial sum there: 15.1333"),
    ("the error of 0.0093", "s11_error_bound", "error 0.00928"),
    ("about 16 times smaller going down", "s11_error_bound", "bound 0.5960"),
    ("\\texttt{np.cumsum} is 8.8\\% too large", "s12_three_sums", "np.cumsum:      1087937.0"),
    ("\\texttt{np.sum} is 0.001\\% too small", "s12_three_sums", "np.sum:         999989.44"),
    ("pieces of 8\\,192 elements", "s12_three_sums", "pieces of 8192: 999989.44"),
    ("adds 0.125, a quarter too much", "s12_three_sums", "adding 0.1 adds 0.125"),
    ("it takes 11 steps", "s13_float_equality", "with x < 1.0: 11 steps"),
    ("$e^{710}$ becomes \\texttt{inf}", "s14_inf_nan", "exp(710): inf"),
    ("$e^{-745}$ is $5\\times10^{-324}$", "s14_inf_nan", "exp(-745): 5e-324"),
    ("the product is gone after only 12 factors", "s16_underflow", "float32 first zero at factor 12"),
    ("they are 69.3 apart", "s16_underflow", "log ratio: 69.3147"),
    ("agrees in both directions for 12 digits", "s17_widths", "up:   16.695311365857272"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_computed_quantities_in_the_prose():
    assert "79\\% of the terms" in TEX and round(1 - (2**21 - 1) / 10_000_000, 2) == 0.79
    assert "$2^{29}$ apart" in TEX and 2**-23 / 2**-52 == 2**29
    assert "8~GB in \\texttt{float64} and 4~GB" in TEX
