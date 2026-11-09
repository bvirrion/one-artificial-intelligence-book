"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/19-bayes-rule.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("1\\,008 of the 10\\,928 positives are ill, so 0.0922", "s01_population", "positive and ill: 1008"),
    ("1\\,008 of the 10\\,928 positives are ill, so 0.0922", "s01_population", "who are ill: 0.0922"),
    ("0.0902, which the population", "s02_rule", "P(ill | positive) = 0.0902"),
    ("The posterior runs from 0.0098 to 0.99", "s03_swap", "0.0001   0.0098"),
    ("The posterior runs from 0.0098 to 0.99", "s03_swap", "0.5   0.9900"),
    ("The odds form gives 0.0902", "s04_odds", "probability 0.0902"),
    ("0.9075 by the odds, and 0.9123 among the 11\\,110", "s05_second_test", "by the odds form: 0.9075"),
    ("0.9075 by the odds, and 0.9123 among the 11\\,110", "s05_second_test", "11110 people with two positives, 0.9123"),
    ("fails the second 0.80 of the time", "s06_shared_errors", "healthy): 0.8022"),
    ("the truth is 0.11", "s06_shared_errors", "the population says 0.1076"),
    ("The mode is at 0.70, the mean at 0.6667, and $P(p > 0.5)$ is 0.8802", "s07_grid", "posterior mean: 0.6667"),
    ("The mode is at 0.70, the mean at 0.6667, and $P(p > 0.5)$ is 0.8802", "s07_grid", "P(bias > 0.5 | data): 0.8802"),
    ("agree to about $10^{-17}$", "s08_order", "e-17"),
    ("Even after 6\\,993 heads in 10\\,000 flips", "s09_zero_prior", "10000 flips,  6993 heads: mode 0.50  P(bias > 0.5) 0.0000"),
    ("agree to $6 \\cdot 10^{-15}$, and both means are 0.6429", "s10_beta", "5.77e-15"),
    ("After 100 flips the strong prior still says 0.600 while the weak says 0.696", "s11_pseudo", "0.6961         0.6000"),
    ("The frequency says 1.0, and the posterior mean under a uniform prior says 0.8", "s12_three_heads", "(n + 2): 0.8"),
    ("one fourth flip in ten", "s13_predictive", "impossible 0.1002"),
    ("The posterior scores 0.5874", "s13_predictive", "mean log loss 0.5874"),
    ("heads 0.7995 of the time", "s13_predictive", "next is heads 0.7995"),
    ("the largest is $-1226.8$, and the posterior mean is 0.6968", "s14_underflow", "largest log likelihood: -1226.8"),
    ("the largest is $-1226.8$, and the posterior mean is 0.6968", "s14_underflow", "posterior mean 0.6968"),
    ("holds it 0.9508 of the time", "s15_credible", "holds it 0.9508 of the time"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
