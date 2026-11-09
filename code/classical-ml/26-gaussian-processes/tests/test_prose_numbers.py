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
    ("forecasts the training mean by the end of the decade, 60 below the truth", "s10_record",
     "for 2019 345.0; actual 385.6 and 405.0; training mean 345.0"),
    ("forecasts the decade to within 0.41", "s12_quadratic", "error of the hidden decade 0.41"),
    ("Neighbours 0.42 apart are correlated at 0.932 across the draws; the kernel says 0.917", "s01_prior",
     "correlation of neighbours 0.42 apart 0.932; the kernel says 0.917"),
    ("The smallest eigenvalue is $-9.4 \\times 10^{-15}$, and 80 of 200 are below zero", "s02_fine_grid",
     "smallest eigenvalue -9.4e-15; 80 eigenvalues below zero"),
    ("had $3.2 \\times 10^{-10}$ to spare", "s01_prior", "smallest eigenvalue 3.2e-10"),
    ("From $10^{-13}$ on it factors", "s03_jitter", "jitter 1e-13: factored"),
    ("Between them it is 0.540 and 0.916", "s04_condition", "x =  5.5: mean  0.356, sd 0.916"),
    ("the mean is 0.048 and the standard deviation 0.999", "s04_condition", "x = 10.0: mean  0.048, sd 0.999"),
    ("the uncertainty of $f$ is 0.21 to 0.29", "s05_noise", "sd of f 0.294"),
    ("the mean is back at 0 and the standard deviation at 1", "s05_noise", "x = 12.00: mean  0.002 (sin -0.537), sd of f 0.999"),
    ("agree to $1.4 \\times 10^{-14}$: mean 2.054 and standard deviation 1.466", "s06_linear",
     "function space: mean [1.341997 2.054012], sd [0.243604 1.466114]"),
    ("At 0.1 the mean is off by 0.568 and the band, 1.45 wide on each side", "s07_length_scale",
     "length-scale  0.1: error of the mean 0.568, band half-width 1.45"),
    ("At 1, 0.178 and 97 percent", "s07_length_scale", "error of the mean 0.178, band half-width 0.52 on average, holds sin(x) at 0.97"),
    ("At 10, 0.704, with a band of 0.21 that holds it on 14 percent", "s07_length_scale",
     "error of the mean 0.704, band half-width 0.21 on average, holds sin(x) at 0.14"),
    ("finds the best, length-scale 1.28 and noise 0.031", "s08_evidence", "length-scale 1.28, noise sd 0.031, log evidence -2.910"),
    ("it stops at length-scale 17.09 and noise 0.311, whose mean spans 0.45 while the data span 1.09", "s08_evidence",
     "length-scale 17.09, noise sd 0.311, log evidence -3.978; the mean spans 0.45, the data 1.09"),
    ("$-3.978$ against $-2.910$", "s08_evidence", "log evidence -3.978"),
    ("The Matérn draws cross their mean 5.8 times between 0 and 10, the RBF draws 3.6", "s09_kernels",
     "Matern 3/2         : crossings of its own mean per draw   5.8"),
    ("a correlation of 1.000 one period apart; the sum keeps 0.984 and the drifting product 0.887", "s09_kernels",
     "periodic x RBF(5)  : crossings of its own mean per draw   9.7; correlation of f(x) with f(x + 2.5) 0.887"),
    ("the forecast falls from 370.7 in 2010 to the training mean, 345.0, by 2019, against 405.0: an error of 48.6",
     "s10_record", "forecast for 2010 370.7, for 2019 345.0; actual 385.6 and 405.0"),
    ("a length-scale of 89 years and noise of 2.48: error 2.99, intervals holding 88 percent", "s10_record",
     "all fitted   : error of the hidden decade 2.99, 90% intervals hold 0.88"),
    ("The fit finds the season, 4.00 in scale, and noise of 0.20", "s11_composite", "season: scale 4.00"),
    ("rises from $-1412.0$ to $-36.7$", "s11_composite", "noise 0.20; log evidence -36.7"),
    ("misses the decade by 1.39, and its intervals hold 42 percent", "s11_composite",
     "composite: error of the hidden decade 1.39, 90% intervals hold 0.42"),
    ("By 2019 the forecast is 2.3 below the truth", "s11_composite", "forecast for 2019: 402.7; actual 405.0"),
    ("The log evidence is $-35.2$, only 1.5 above", "s12_quadratic", "log evidence -35.2"),
    ("2019 is forecast at 405.5 against 405.0", "s12_quadratic", "forecast for 2019: 405.5; actual 405.0"),
    ("The matrix's condition number is $9.4 \\times 10^{10}$", "s13_inverse", "condition number of K 9.4e+10"),
    ("526 of 997 variances are negative, down to $-2.7 \\times 10^{-6}$", "s13_inverse",
     "explicit inverse: 526 of 997 variances below zero, smallest -2.7e-06"),
    ("from 0.010 s at $n = 500$ to 7.1 s at $n = 8\\,000$", "s14_cubic", "n = 8000: Cholesky 7.117 s"),
    ("The fitted slope over all sizes is 2.29; from 4\\,000 to 8\\,000 alone, 2.74", "s14_cubic",
     "slope of log time against log n: 2.29; from 4000 to 8000 alone: 2.74"),
    ("The exact fit's error is 0.0404 in 4.33 s", "s15_inducing", "exact, n = 4000: error 0.0404, 4.33 s"),
    ("A subset of 400 points errs by 0.0923", "s15_inducing", "subset of data error 0.0923"),
    ("100 inducing points reach the exact fit's 0.0404 in 0.015 s", "s15_inducing", "inducing points error 0.0404 in 0.015 s"),
    ("Fifty inducing points err by 0.0352", "s15_inducing", "inducing points error 0.0352"),
    ("agree with ours to $6.1 \\times 10^{-16}$", "s16_sklearn", "largest difference: mean 5.6e-16, sd 6.1e-16"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
