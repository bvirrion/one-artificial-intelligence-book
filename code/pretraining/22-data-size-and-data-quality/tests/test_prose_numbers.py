"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/22-data-size-and-data-quality.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("From 0.28 passes to 4, the held-out loss rises by 0.07", "s01_axis", "262,144     4.00    3.4643"),
    ("at 32 by 0.89, where the training loss is 2.35 and the gap 1.93", "s01_axis",
     "32,768    32.00    4.2860  2.3527  1.9333"),
    ("Even the step from 0.28 passes to one costs 0.027", "s01_axis", "1,048,576     1.00    3.4213"),
    ("At 32 passes G1 pays 0.49, G3 0.89 and G4 1.18", "s02_sizes",
     "G4        442,080  3.3472  +1.184  +0.298  +0.100  +0.052  +0.032  -0.006"),
    ("At 32 passes G1 pays 0.49, G3 0.89 and G4 1.18", "s02_sizes",
     "G1         48,480  3.6265  +0.489  +0.187  +0.113  +0.026  +0.053  -0.022"),
    ("0.09 to 0.11 at eight, 0.03 to 0.07 at four", "s02_sizes",
     "G3        171,264  3.3947  +0.891  +0.260  +0.093  +0.070  +0.030  +0.027"),
    ("its training loss at 32 passes, 2.00 against G1's 3.12", "s02_sizes", "-0.022     3.1213"),
    ("its training loss at 32 passes, 2.00 against G1's 3.12", "s02_sizes", "-0.006     1.9959"),
    ("at sixteen 0.590, at 32 only 0.096", "s03_factor", "65,536       15    3.6552   619,028      0.590"),
    ("at sixteen 0.590, at 32 only 0.096", "s03_factor", "32,768       31    4.2860   100,751      0.096"),
    ("The fitted $R^{*}$ is 4.85", "s03_factor", "fitted R* = 4.85 repetitions"),
    ("the run is worth 100\\,751", "s03_factor", "100,751"),
    ("Random tokens cost 0.25 at 30\\,\\% and 0.60 at 60\\,\\%, against 0.21 and 0.40", "s04_junk",
     "random      30%  3.5972  3.7073 +0.2501"),
    ("Random tokens cost 0.25 at 30\\,\\% and 0.60 at 60\\,\\%, against 0.21 and 0.40", "s04_junk",
     "none             3.5853  3.6382 +0.2097"),
    ("Shuffled words cost 0.05 and 0.12; spam 0.11 and 0.29", "s04_junk", "spam        30%  3.5217  3.4948 +0.1062"),
    ("Shuffled words cost 0.05 and 0.12; spam 0.11 and 0.29", "s04_junk", "spam        60%  3.7059  3.6752 +0.2885"),
    ("the run trained on spam ends at 2.5188 and the clean run at 3.5294", "s05_dirty_val",
     "spam      dirty     3.5217   0.1787     2.5188"),
    ("Random tokens give the same reversal, 4.4024 against 5.4838", "s05_dirty_val",
     "random    clean     3.3947  10.3583     5.4838"),
    ("The filter catches all the random tokens, 99.8\\,\\% of the spam, 6.8\\,\\% of the word salad and 1.00\\,\\%",
     "s06_filter", "salad           6.8%      1.00%   3,609,000  3.4530    3.4515  3.4021"),
    ("the random-token and spam corpora end at 3.3847 and 3.3891, below the clean run's 3.4021", "s06_filter",
     "spam           99.8%      1.00%   2,580,417  3.5082    3.3891  3.4021"),
    ("ends 0.035 above itself unfiltered", "s06_filter", "clean, filtered in three orders: 3.4294"),
    ("At one pass each, the dirty corpus ends at 3.0300 after 3\\,709\\,952 tokens and the filtered one at 3.0209",
     "s07_epochs", "filtered    2,578,595     one pass    2,578,432    1.00    3.0209"),
    ("A run is noisy by 0.0635 and an effect by 0.0317", "s08_factorial",
     "one run's seed noise 0.0635; an effect's standard error 0.0317"),
    ("The small corpus costs 0.136, junk 0.300, near copies 0.089", "s08_factorial",
     "near copies                         +0.0887  (  +2.8 standard errors)"),
    ("A large clean corpus beats a small dirty one by 0.43", "s08_factorial",
     "large and clean against small and dirty: -0.4296"),
    ("Random tokens cost 0.08 and 0.06 more than the lost budget at the two shortest lengths", "s09_shift",
     "+0.0813       +0.0510"),
    ("Spam goes from 0.05 above the budget to 0.06 below it and back to 0.02 above", "s09_shift",
     "+0.0155       +0.0205"),
    ("A random token is worth $-0.36$ and $-0.39$ clean tokens, a spam token 0.31 and 0.25", "s10_exchange",
     "spam 60%                3.6906                576,276           0.550           0.249"),
    ("Filtered, the random-token and spam corpora are worth 1.02 and 1.01", "s10_exchange",
     "random 30%, filtered    3.3847              1,071,654           1.022"),
    ("The clean corpus itself prices at 0.985", "s10_exchange", "clean, for scale        3.4021              1,033,062           0.985"),
    ("Filtering leaves 91\\,464 tokens for 11.5 passes and recovers 0.075 of it: 3.5725 against 3.6476", "s11_scarce",
     "filtered       91,464   91,464    11.5  3.5727  3.5723  3.5725"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_derived_numbers():
    assert round(3.4643 - 3.3947, 2) == 0.07 and round(3.4874 - 3.3947, 2) == 0.09
    assert round(3.6552 - 3.3947, 2) == 0.26 and round(4.2860 - 3.3947, 2) == 0.89
    assert round(1.184 / 0.489, 1) == 2.4 and round(15.4 / 4.85) == 3
    assert round(32_768 * (1 + 4.85), -3) == 192_000
    assert round(3.5294 - 2.5188, 2) == 1.01 and round(5.4838 - 4.4024, 2) == 1.08
    assert round(3.5217 - 3.3947, 2) == 0.13 and round(3.5972 - 3.3947, 2) == 0.20
    assert round(3.5289 - 3.5090, 2) == 0.02 and round(3.7073 - 3.5972, 2) == 0.11
    assert round(3.4095 - 3.3947, 3) == 0.015
    assert round(3.4253 - 3.4164, 3) == 0.009 and round(3.4294 - 3.3947, 3) == 0.035
    assert round(3.4313 - 3.3947, 2) == 0.04 and round(3.4425 - 3.4038, 2) == 0.04
    assert round(3_709_952 / 2_578_432 - 1, 2) == 0.44 and round(3.5972 - 3.3804, 2) == 0.22
    assert round(3.0300 - 3.0209, 3) == 0.009
    assert round(0.0635 / (3.4095 - 3.3947)) == 4 and round(2**0.5 * 0.0635, 2) == 0.09
    assert round(0.1358 / 0.4296, 2) == 0.32 and round(1 - 0.97**64, 2) == 0.86
    assert round(1_048_576 / (0.7 * 3_710_719), 1) == 0.4
    assert round(3.6476 - 3.4810, 3) == 0.167 and round(3.6476 - 3.5725, 3) == 0.075
    assert round(3.5853 - 3.5972, 3) == -0.012 and 3.5217 < 3.5853
