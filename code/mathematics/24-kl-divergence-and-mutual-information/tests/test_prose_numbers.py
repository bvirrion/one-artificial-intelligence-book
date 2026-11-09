"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/24-kl-divergence-and-mutual-information.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("A model that says 0.99 costs 2.33 bits a flip more", "s01_kl", "KL = 2.3292 bits"),
    ("At 0.99 they differ by a factor of 2.5", "s02_reverse", "scipy 2.3292   torch 0.9192"),
    ("The reverse is 0.1541 bits", "s04_support", "KL(q || p) = 0.1541 bits"),
    ("0.53, 1.53 or 3.52 bits", "s04_support", "1e-03: KL(p || q) = 0.5310"),
    ("0.53, 1.53 or 3.52 bits", "s04_support", "1e-06: KL(p || q) = 1.5261"),
    ("0.53, 1.53 or 3.52 bits", "s04_support", "1e-12: KL(p || q) = 3.5193"),
    ("The direct route costs twice the route through the fair coin", "s07_triangle", "= 1.2680"),
    ("The direct route costs twice the route through the fair coin", "s07_triangle", "= 2.5359"),
    ("Forward: mean 0, standard deviation 2.09", "s05_two_fits", "forward: mean  0.0000   sd 2.0881"),
    ("Reverse: one peak, with standard deviation 0.60", "s05_two_fits", "reverse: mean  1.9971   sd 0.6049"),
    ("its KL is close to $\\ln 2 = 0.693$", "s05_two_fits", "KL 0.6918 nats"),
    ("0.32 nats one way, 0.81 the other", "s06_gaussians", "formula 0.3181"),
    ("0.32 nats one way, 0.81 the other", "s06_gaussians", "formula 0.8069"),
    ("Both formulas give 0.2564 bits", "s08_mutual", "KL(joint || product) = 0.2564"),
    ("Each margin has entropy 0.971 bits", "s08_mutual", "0.2564"),
    ("0.82 bits at lag 1", "s09_lags", "lag  1: I = 0.8237"),
    ("yet the formula gives 0.0048 bits", "s09_lags", "shuffled text: 0.0048"),
    ("at lag 50 the corpus's 0.0053 bits", "s09_lags", "lag 50: I = 0.0053"),
    ("At 1\\,000 pairs, 0.53 bits", "s10_bias", "  1000    0.5266     0.4508"),
    ("at 1\\,000 pairs it is 14\\% low, and at 100 it is nearly twice", "s10_bias", "   100    2.5248     4.5084"),
    ("1.18 bits per character with 5 characters of context", "s11_in_sample", "5 characters back: H = 1.1774"),
    ("there are 59\\,891 different contexts", "s11_in_sample", "1.1774"),
    ("stops falling at 3 characters back, 2.51 bits", "s12_held_out", "3 characters back: 2.5052"),
    ("\\texttt{bz2} spends 2.20 bits per character", "s13_compressors", "after the training text 2.2014"),
    ("Correlation $-0.002$. Mutual information 2.81 bits, against 0.003", "s14_square", "correlation: -0.0022"),
    ("Correlation $-0.002$. Mutual information 2.81 bits, against 0.003", "s14_square", "20 bins each: 2.8083"),
    ("0.82, 0.37 and 0.21 bits", "s15_processing", "I(previous; kind(next))  = 0.3729"),
    ("0.82, 0.37 and 0.21 bits", "s15_processing", "I(kind(previous); kind(next)) = 0.2147"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
