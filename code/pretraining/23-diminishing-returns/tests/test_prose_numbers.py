"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/23-diminishing-returns.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("from G1 on a million tokens at 3.6880 to G4 on four million at 2.8023", "s01_frontier",
     "      G4   4,194,304   1.11e+13    2.8023       1.37         0.079"),
    ("Step by step the gain a doubling runs from 0.046 to 3.944", "s01_frontier", "0.03         3.944"),
    ("Step by step the gain a doubling runs from 0.046 to 3.944", "s01_frontier", "1.82         0.046"),
    ("over the 5.19 doublings it averages 0.171", "s01_frontier", "over 5.19 doublings, 0.171 a doubling"),
    ("come out as 2.4 and 3.9 nats a doubling", "s01_frontier", "0.03         2.424"),
    ("0.182 and 0.181 a doubling at $1.22 \\times 10^{12}$", "s02_doublings",
     " 1.22e+12            90,101  3.251  0.182 (0.154 to 0.229)      91,169  3.255  0.181 (0.167 to 0.201)"),
    ("the floor form says 0.300 and Kaplan's 0.203", "s02_doublings", "0.300 (0.265 to 0.369)"),
    ("0.041 against 0.129", "s02_doublings", "0.041 (0.017 to 0.104)     666,763  2.309  0.129"),
    ("the floor form's interval is 0.037 to 0.138 and Kaplan's is 0.135 to 0.156", "s02_doublings",
     "0.067 (0.037 to 0.138)     343,503  2.587  0.144 (0.135 to 0.156)"),
    ("near 336\\,106 parameters on 8\\,044\\,162 tokens, at 2.718", "s03_local",
     "  1.52e+13    336,106   8,044,162   2.718     2.775     2.631"),
    ("0.161 over the first two doublings and 0.096 over the next two, with a noise of 0.008", "s03_local",
     "a doubling buys 0.161 over the first two, 0.096 over the next two; one optimum is noisy by 0.012 over seeds, so"
     " each gain by 0.008"),
    ("0.041 against 0.075, with its break at 874\\,436 tokens", "s04_break", "one break  0.0408    0.1204"),
    ("0.041 against 0.075, with its break at 874\\,436 tokens", "s04_break", "break at 874,436 tokens"),
    ("predicts left-out runs worse, 0.120 against 0.112", "s04_break", "one slope  0.0748    0.1119"),
    ("misses the longest run by $-0.223$ and the one-break law by $+0.289$", "s04_break", "+0.026  -0.091  -0.223"),
    ("misses the longest run by $-0.223$ and the one-break law by $+0.289$", "s04_break", "+0.154  +0.235  +0.289"),
    ("The one-slope law's floor is 0.00 from six lengths and 1.74 from nine", "s04_break", "0.00 / 1.74"),
    ("The one-break law's floor is 3.06 from six lengths", "s04_break", "3.06 / 2.73"),
    ("Up to 2$^{19}$ tokens a run is short enough", "s04_break",
     "measured: 4.544, 4.083, 3.870, 3.751, 3.415, 3.087, 2.911, 2.827, 2.772"),
    ("with a mean error of 0.003 over all eleven; it misses the two runs of twice the length by 0.046 and 0.034",
     "s05_stop", "half +0.003, +0.046"),
    ("From a quarter it projects too low by 0.23 on average and by up to 0.48", "s05_stop", "quarter -0.233, -0.479"),
    ("G4's first seed is projected at 2.761 and on course, and it ends at 2.802", "s05_stop",
     "  G4    1   4,194,304  2.8023     2.7607    2.7905    2.4313"),
    ("the ratio of what remains to what the last doubling bought is 0.91 for G1, 0.84 for G3 and 0.87 for G4",
     "s05_stop", "G1 0.91, 2.85; G3 0.84, 2.08; G4 0.87, 1.78"),
    ("Quantitative finance slows the most, from 0.162 to 0.089, and chemistry the least, from 0.153 to 0.110",
     "s06_domains", "quant         3.104    2.780    2.603    0.162    0.089   0.017"),
    ("Quantitative finance slows the most, from 0.162 to 0.089, and chemistry the least, from 0.153 to 0.110",
     "s06_domains", "chemistry     3.306    2.999    2.779    0.153    0.110   0.006"),
    ("Biology starts highest, at 3.558", "s06_domains", "biology       3.558"),
    ("the share of next words right rises from 0.068 to 0.095", "s07_behaviour",
     "  G4   4,194,304  1.11e+13    2.8023      0.095  0.015    0.494"),
    ("G3 on four million tokens, the second-best loss, repeats the most", "s07_behaviour",
     "  G3   4,194,304  4.31e+12    2.9109      0.085  0.014    0.775"),
    ("a doubling on the optimal path buys 0.082 under the floor form and 0.151 under Kaplan's", "s08_alternative",
     "buys 0.082 (floor form) or 0.151 (Kaplan's)"),
    ("Their optima at twice the budget are 2.720 and 2.559, and G4 on twice the tokens reaches 2.670",
     "s08_alternative", "the best loss at 2C: 2.720 (floor form) or 2.559 (Kaplan's); G4 on twice the tokens, at 2C: 2.670"),
    ("the tied head, is worth 0.38 to 0.54 of a doubling", "s08_alternative", "+0.030    0.89x   +0.54 to +0.38"),
    ("a wider, shallower shape 0.24 to 0.40", "s08_alternative", "+0.029    0.97x   +0.40 to +0.24"),
    ("taking away warmup costs 0.31 to 0.57 doublings", "s08_alternative", "-0.047    1.00x   -0.57 to -0.31"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(3.6880 - 3.2364, 2) == 0.45 and round(2.9109 - 2.8023, 2) == 0.11
    assert round(1.12e12 / 1.2e13, 2) < 0.1 and (1.11e13 - 4.31e12) / 1.2e13 > 0.5
    assert round(2.775 - 2.718, 3) == 0.057 and round(2.718 - 2.631, 3) == 0.087
    assert round((0.161 - 0.096) / 0.008) == 8
    assert round(8_044_162 / 3_710_719, 1) == 2.2 and round(16_777_216 / 3_710_719, 1) == 4.5
    assert round((2.911 - (2.718 - 0.032)) / 2, 2) == 0.11
    assert round((4.544 - 3.751) / 3, 2) == 0.26 and round(3.751 - 3.415, 2) == 0.34
    assert round(3.415 - 3.087, 2) == 0.33 and round(2.911 - 2.827, 3) == 0.084 and round(2.827 - 2.772, 3) == 0.055
    naive = [2.8547 - 2.9109, 2.7607 - 2.8023, 3.3654 - 3.3753, 3.3668 - 3.3721, 2.8794 - 2.9136, 2.8648 - 2.9122,
             2.7511 - 2.7906, 2.7374 - 2.7860]
    assert max(naive) < 0 and round(-max(naive), 3) == 0.005 and round(-min(naive), 3) == 0.056
    assert round(-sum(naive) / 8, 3) == 0.035
    assert round(3.6880 - 2.8023, 2) == 0.89 and round(0.095 - 0.068, 3) == 0.027
    assert round(8_388_608 / 3_710_719, 2) == 2.26 and round(2.720 - 2.670, 2) == 0.05
    assert round(3.1941 - 3.0868, 3) == 0.107 and round(0.107 / 0.011) == 10
