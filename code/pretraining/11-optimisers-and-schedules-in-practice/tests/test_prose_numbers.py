"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
import statistics
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/11-optimisers-and-schedules-in-practice.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the peaks span a factor of five", "s01_survey", "a factor of 5.0"),
    ("by 0.031 nats, on every one of five seeds", "s02_floor", "five seeds: mean difference +0.0315"),
    ("would have seen 0.026", "s02_floor", "seed 1 alone: 0.95 loses by 0.0259"),
    ("ranges from 3.2477 to 3.2719, and its standard deviation is 0.0087", "s02_floor",
     "standard deviation of one run, beta2 0.999: 0.0087"),
    ("One seed per arm resolves 0.025, five resolve 0.011", "s02_floor",
     " 1 seeds per arm: two standard errors of a difference = 0.0247"),
    ("One seed per arm resolves 0.025, five resolve 0.011", "s02_floor",
     " 5 seeds per arm: two standard errors of a difference = 0.0110"),
    ("twenty would be needed to see 0.0055", "s02_floor", "20 seeds per arm: two standard errors of a difference = 0.0055"),
    ("falls from 3.265 to 3.156", "s03_peak", "2.0e-03    3.2719    3.2590    3.2654"),
    ("falls from 3.265 to 3.156", "s03_peak", "8.0e-03    3.1516    3.1606    3.1561"),
    ("seed~1 scores 3.149, the best number in the table, and seed~2 scores 3.640", "s03_peak",
     "1.6e-02    3.1486    3.6395    3.3941"),
    ("Its steepest fall is at $1.1 \\times 10^{-2}$ and a tenth of its lowest point at $1.2 \\times 10^{-2}$", "s03_peak",
     "steepest fall at 1.1e-02, lowest point at 1.2e-01, a tenth of it 1.2e-02"),
    ("to 5.39 at step 10, and then stalls: 5.28 at step 50", "s04_warmup",
     "8.0e-03    0    6.28,  5.39,  5.28,  4.50,  6.28        3.5041"),
    ("it ends at 3.504 against 3.152", "s04_warmup", "8.0e-03  100    6.28,  6.07,  4.81,  3.93,  6.28        3.1516"),
    ("4.460 against 3.192", "s04_warmup", "3.2e-02    0    6.28,  5.40,  5.28,  4.98,  6.28        4.4597"),
    ("the training loss reaches 9.07 at some step", "s04_warmup",
     "3.2e-02  100    6.28,  5.68,  5.03,  4.67,  9.07        3.9341"),
    ("With 400 steps the same peak ends at 3.192", "s04_warmup",
     "3.2e-02  400    6.28,  6.07,  4.81,  4.01,  6.28        3.1917"),
    ("400 steps of warmup end 0.014 below 100 steps", "s04_warmup",
     "8.0e-03  400    6.28,  6.22,  5.35,  3.98,  6.29        3.1378"),
    ("the last step uses $7.8 \\times 10^{-3}$", "s05_length", "by hand over 1,000    7.8e-03   3.4320   3.4448   3.4384"),
    ("reaches $5.5 \\times 10^{-9}$ on its last step", "s05_length", "cosine over 2,000     5.5e-09"),
    ("it stops at $5.9 \\times 10^{-4}$", "s05_length", "cosine over 2,400     5.9e-04   3.1226   3.1222   3.1224"),
    ("A floor of a tenth is better by 0.016", "s05_length", "floor of a tenth      8.0e-04   3.1436   3.1369   3.1403"),
    ("That schedule ends at 86\\,\\% of its peak, $6.9 \\times 10^{-3}$, and loses 0.125", "s05_length",
     "cosine over 8,000     6.9e-03   3.2834   3.2792   3.2813"),
    ("the pooled standard deviation of a run is 0.0207", "s06_betas", "pooled sd of one run 0.0207"),
    ("two standard errors of a difference are 0.0415", "s06_betas", "2-seed means 0.0415"),
    ("0.95 is still the highest, 0.037 behind", "s06_betas", "beta2 0.95      3.2182   3.1674   3.1928   +0.0367"),
    ("SGD's best is 3.432", "s07_rivals", "SGD, momentum 0.9    3.0e-01    3.4320"),
    ("Adam and AdamW differ by 0.000 to 0.036", "s07_rivals", "Adam                 1.6e-02    3.1847"),
    ("Adam and AdamW differ by 0.000 to 0.036", "s07_rivals", "AdamW, decay 0.1     1.6e-02    3.1486"),
    ("seed~4 scores 3.1878, 0.95 on seed~8 scores 3.1488", "s08_paired",
     "   4  3.1878    3.2174  +0.0296      8   3.1488   -0.0390"),
    ("The paired differences have a standard deviation of 0.0278, the unpaired 0.0324, and one run's is 0.0154",
     "s08_paired", "paired    mean difference +0.0279, sd of a difference 0.0278"),
    ("the unpaired 0.0324", "s08_paired", "unpaired  mean difference +0.0042, sd of a difference 0.0324"),
    ("one run's is 0.0154 for 0.999", "s08_paired", "sd of one run: 0.999 0.0154"),
    ("asks for 31 seeds paired and 43 unpaired", "s08_paired", "under 0.01: 31"),
    ("asks for 31 seeds paired and 43 unpaired", "s08_paired", "under 0.01: 43"),
    ("on seed~1, 0.95 ran 0.067 behind", "s08_paired", "   1  3.1516    3.2182  +0.0666"),
    ("A warmup of 50 steps scores 3.1516 on seed~1", "s09_protocol", "recipe 3.1516, warmup 50 3.1516"),
    ("is chosen with a lead of 0.0033", "s09_protocol", "chosen: beta1 0.85, ahead of the recipe by 0.0033"),
    ("from $-0.065$ to $+0.039$", "s09_protocol", "difference -0.0129, 95 % interval [-0.0652, +0.0394]: undetectable"),
    ("by 0.048 at half the budget and 0.057 on G2", "s10_second",
     "difference +0.0477, 95 % interval [-0.1629, +0.2583]: undetectable"),
    ("with an interval from 0.009 to 0.105", "s10_second", "difference +0.0569, 95 % interval [+0.0094, +0.1045]: a better"),
    ("better by 0.122 on every seed, with an interval from 0.105 to 0.138", "s11_recipe",
     "difference -0.1217, 95 % interval [-0.1384, -0.1051]: b better"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    a = [3.2719, 3.2590, 3.2600, 3.2633, 3.2477]
    b = [3.2978, 3.2924, 3.2976, 3.2889, 3.2825]
    d = [y - x for x, y in zip(a, b, strict=True)]
    assert round(max(a) - min(a), 3) == 0.024 and round(max(b) - min(b), 3) == 0.015 and round(max(d) - min(d), 3) == 0.012
    assert "over 0.012 against 0.015 and 0.024" in TEX
    assert round(3.2654 - 3.1561, 3) == 0.109 and round(3.4228 - 3.2654, 2) == 0.16 and round(3.6395 - 3.1486, 2) == 0.49
    assert round(3.5041 - 3.1516, 2) == 0.35 and round(0.35 / 0.0087) == 40 and round(3.1917 - 3.1516, 3) == 0.040
    assert round(3.4384 - 3.1561, 3) == 0.282 and round(3.1561 - 3.1224, 3) == 0.034 and round(3.2813 - 3.1561, 3) == 0.125
    assert round(5.9e-4 / 8e-3, 2) == 0.07 and round(6.9e-3 / 8e-3, 2) == 0.86 and round(7.8e-3 / 8e-3, 2) == 0.97
    assert round(3.2182 - 3.1674, 3) == 0.051 and round(0.0207 / 0.0087, 1) == 2.4
    assert round(3.4320 - 3.1516, 2) == 0.28 and round(3.5815 - 3.4320, 2) == 0.15
    assert round(3.1878 - 3.1488, 3) == 0.039 and round(0.039 / 0.0087) == 4
    assert round(0.0394 + 0.0652, 2) == 0.10 and round(0.2583 + 0.1629, 2) == 0.42 and round(3.6558 - 3.5237, 2) == 0.13
    old, new = [3.2719, 3.2590, 3.2600], [3.1436, 3.1369, 3.1451]
    assert all(n < o for o, n in zip(old, new, strict=True))
    assert abs(statistics.mean(new) - statistics.mean(old) + 0.1217) < 1e-4
    paired = [0.0666, 0.0067, 0.0086, 0.0296]
    assert all(x > 0 for x in paired) and "four losses in four" in TEX
