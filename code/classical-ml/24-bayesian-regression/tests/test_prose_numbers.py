"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("Least squares says 1.70, and nothing more", "s05_predictive", "least squares 1.70"),
    ("says 2.05, with a standard deviation of 1.55", "s05_predictive", "at x = 10: predictive mean 2.05, sd 1.55"),
    ("they range from $-12.70$ to $8.56$", "s01_prior", "-12.70"),
    ("they range from $-12.70$ to $8.56$", "s01_prior", "+8.56"),
    ("The posterior mean is $(1.164, 0.089)$, near least squares' $(1.29, 0.041)$", "s02_posterior",
     "posterior mean [1.164 0.089]"),
    ("correlated at $-0.721$", "s02_posterior", "correlation -0.721"),
    ("falls from 0.402 to 0.168 as the points arrive", "s03_sequential", "after x = 3.25: mean [1.164 0.089], slope sd 0.168"),
    ("makes the slope 0.556", "s03_sequential", "after x = 2.55: mean [0.218 0.556], slope sd 0.402"),
    ("the drawn lines have mean 2.09 and standard deviation 1.47; exactly, 2.05 and 1.47", "s04_samples",
     "at x = 10, mean 2.09, sd 1.47"),
    ("the predictive standard deviation is 0.56, mostly noise", "s05_predictive",
     "at x =  2: predictive mean 1.34, sd 0.56 (noise 0.50, weights 0.24)"),
    ("At $x = 10$ it is 1.55, mostly the weights", "s05_predictive", "sd 1.55 (noise 0.50, weights 1.47)"),
    ("the intervals hold for 0.900 and 0.897; fixed, for 0.894 and 0.902", "s06_coverage",
     "truth fixed at (1, 0.2)    : 90% intervals hold at x = 2 for 0.894, at x = 10 for 0.902"),
    ("0.843 at $x = 2$, 0.749 at 4, 0.587 at 6 and 0.369 at 10", "s07_noise_only",
     "noise only                    0.843   0.749   0.587   0.369"),
    ("0.91 becomes 0.46, and 2.55 becomes 1.30", "s08_wrong_noise", "[0.46 1.3 ], intervals hold [0.602 0.592]"),
    ("the largest difference is $2 \\times 10^{-16}$", "s09_ridge", "largest difference 2.2e-16"),
    ("With 5 points, the evidence prefers noise 0.61 and prior scale 0.82", "s10_evidence",
     "n =  5: evidence highest at noise sd 0.61, prior sd 0.82"),
    ("With 50 it finds the noise, 0.50, and prefers a prior scale of 0.61", "s10_evidence",
     "n = 50: evidence highest at noise sd 0.50, prior sd 0.61"),
    ("The line's intervals hold 0.802 of the time with 5 points and 0.603 with 5\\,000", "s11_misspecified",
     "  5000         0.603                0.023"),
    ("the weights' half-width falls from 0.749 to 0.023", "s11_misspecified", "     5         0.802                0.749"),
    ("After 5 points the weights have barely moved, $(0.003, 0.004)$", "s12_tight_prior",
     "5 points: posterior mean [0.003 0.004]"),
    ("After 50\\,000 the intercept is at 0.847 with a standard deviation of 0.004", "s12_tight_prior",
     "50000 points: posterior mean [0.847 0.255], sd [0.004 0.002]"),
    ("to 0.378 at 5\\,000 points", "s12_tight_prior", "5000 points: posterior mean [0.436 0.378]"),
    ("Both hold for 0.913 of test days", "s13_rentals", "intervals hold for 0.913 of test days"),
    ("The evidence's noise, 620, is close to the residual standard deviation, 625", "s13_rentals",
     "noise sd 620 by the evidence; sd 622 to 635"),
    ("By third: 0.967, 0.967 and 0.803", "s13_rentals", "low to high: 0.967 0.967 0.803"),
    ("The precision's condition number is $1.3 \\times 10^{17}$", "s14_cholesky", "1.3e+17"),
    ("The inverse leaves a relative residual of $4.8 \\times 10^{-8}$, the Cholesky solve $2.4 \\times 10^{-13}$",
     "s14_cholesky", "= 2.4e-13"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
