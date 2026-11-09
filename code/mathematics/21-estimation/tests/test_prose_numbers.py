"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/21-estimation.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("The peak is at 0.700. The area under the curve is 0.000758", "s01_grid", "peak at p = 0.700"),
    ("The peak is at 0.700. The area under the curve is 0.000758", "s01_grid", "area under the curve: 0.000758"),
    ("0.7 explains these flips 2.3 times better than 0.5", "s01_grid", "L(0.7) = 0.002224"),
    ("At 10\\,000 flips the likelihood is 0.000 everywhere", "s02_log", "n =  10000: largest likelihood 0.000e+00"),
    ("The estimates are 3.03 and 3.70", "s03_gaussian", "mean 3.03053   variance 3.69546"),
    ("At $n = 5$, \\texttt{np.var} averages 0.7981. With \\texttt{ddof=1} it averages 0.9976", "s04_bias",
     "   5   0.7981            0.9976"),
    ("The new rolls include it 19 times", "s05_zero", "new rolls of face 6: 19"),
    ("Face 6 gets 0.028. The log-likelihood is $-1611.2$, close to the true probabilities' $-1598.4$", "s06_map",
     "-1611.2"),
    ("Face 6 gets 0.028. The log-likelihood is $-1611.2$, close to the true probabilities' $-1598.4$", "s06_map",
     "-1598.4"),
    ("the estimate is 0.239", "s07_least_squares", "sigma = 0.23930"),
    ("spread by 0.01837. The formula says 0.01835", "s08_sampling", "spread of the slopes: 0.01837"),
    ("spread by 0.01837. The formula says 0.01835", "s08_sampling", "0.01835"),
    ("0.9432 at $n = 50$. At $n = 10$, 0.9176", "s09_z", "n = 50: covers 0.9432"),
    ("0.9432 at $n = 50$. At $n = 10$, 0.9176", "s09_z", "n = 10: covers 0.9176"),
    ("At $n = 3$ it is 4.303, and 1.96 covers only 0.8131", "s10_t", "  3   0.8131     4.303"),
    ("Four of 100 miss. Nothing in experiment 41", "s11_hundred", "missed: 4 of 100, experiments [41"),
    ("$[4.65, 6.14]$", "s11_hundred", "experiment 0: [4.651, 6.139]"),
    ("The bootstrap says 0.1517 from one sample. The truth, from 100\\,000 new samples, is 0.1417", "s12_bootstrap",
     "bootstrap standard error: 0.1517"),
    ("The bootstrap says 0.1517 from one sample. The truth, from 100\\,000 new samples, is 0.1417", "s12_bootstrap",
     "spread over 100000 new samples: 0.1417"),
    ("0.933: a little below 0.95", "s13_percentile", "covers 0.933"),
    ("Coverage 0.000", "s14_maximum", "covers 0.000"),
    ("Independent resampling covers 0.450. Blocks of 20 cover 0.840", "s15_dependent",
     "independent resampling covers 0.450"),
    ("Independent resampling covers 0.450. Blocks of 20 cover 0.840", "s15_dependent", "blocks of 20 cover 0.840"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
