"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/07-distribution-shift.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/07-distribution-shift"
NONE = "none       0.911     0.0175      0.0210  $866"
COV = "covariate  0.930     0.0148      0.0161  $528"
LAB = "label      0.928     0.0427      0.0584  $1,990"
CON = "concept    0.777     0.0081      0.0189  $1,506"

CLAIMS = [
    ("it costs \\$1\\,506 per 1\\,000 orders instead of \\$866", "s02_effect", CON),
    ("from 65\\,\\% to 95\\,\\%", "s01_scenarios", "app or mobile 94.9%"),
    ("the model is better than ever: \\$528", "s02_effect", COV),
    ("The threshold is 0.18", "s01_scenarios", "threshold 0.18"),
    ("65.2\\,\\% of orders come from phones or the app and 2.10\\,\\% are fraud", "s01_scenarios",
     "none     : 44,870 orders, app or mobile 65.2%, fraud 2.10%, address mismatch among frauds 45.0%"),
    ("the label scenario the second to 5.84\\,\\%", "s01_scenarios", "fraud 5.84%"),
    ("cuts the share of frauds with mismatched addresses from 45.0\\,\\% to 9.6\\,\\%", "s01_scenarios",
     "address mismatch among frauds 9.6%"),
    ("With no shift: AUC 0.911, \\$866 per 1\\,000", "s02_effect", NONE),
    ("Covariate: AUC 0.930, \\$528", "s02_effect", COV),
    ("Label: AUC 0.928, a mean score of 0.0427 against a fraud rate of 0.0584, \\$1\\,990", "s02_effect", LAB),
    ("Concept: AUC 0.777, a mean score of 0.0081 against 0.0189, \\$1\\,506", "s02_effect", CON),
    ("(1.61\\,\\% instead of 2.10\\,\\%)", "s01_scenarios", "fraud 1.61%"),
    ("its mean score is 0.0148 for a fraud rate of 0.0161, no further from it than with no shift (0.0175 for "
     "0.0210)", "s02_effect", NONE),
    ("The covariate scenario moves the device (0.302)", "s03_ks", "device                  0.005      0.302*"),
    ("One value stands out: the device under the covariate shift, 0.7018", "s04_psi",
     "device                    0.0001     0.7018"),
    ("With no shift, 30 of 330 daily tests have $p < 0.05$ and 3 survive Holm's correction", "s05_many_features",
     "none     : 330 daily tests over 30 days; p < 0.05: 30; after Holm, each day: 3"),
    ("With the covariate shift, 75 and 41", "s05_many_features", "p < 0.05: 75; after Holm, each day: 41"),
    ("The AUC is 0.543 with no shift, 0.676 under the covariate shift (78\\,\\% of the gain on the device), 0.550 "
     "under the label shift and 0.545 under the concept shift", "s06_classifier",
     "covariate: AUC 0.676, permutation p 0.001, top feature device (78% of the gain)"),
    ("The campaign moves the coupon share from 20.1\\,\\% to 70.0\\,\\%: KS 0.501, PSI 1.124, classifier AUC 0.768",
     "s07_harmless", "harmless: coupon share 70.0%, KS 0.501 (p 0.0e+00), PSI 1.124, classifier AUC 0.768"),
    ("The cost goes from \\$866 to \\$840; the model puts 0.3\\,\\% of its gain on the coupon", "s07_harmless",
     "cost $840 per 1,000; the model's gain on coupon 0.3%"),
    ("The block rate goes from 0.0156 to 0.0435", "s08_bbse", "block rate: reference 0.0156, now 0.0435"),
    ("BBSE estimates the new fraud rate at 0.0669; the generator says 0.0584", "s08_bbse",
     "fraud rate: reference 0.0205, estimated now 0.0669, true now 0.0584"),
    ("With no wave the estimate is 3.3\\,\\% high", "s09_bbse_check", "x1       0.0210     0.0217   +3.3%"),
    ("Under waves of 2 and 3 times it is 10.5\\,\\% and 14.5\\,\\% high", "s09_bbse_check",
     "x3       0.0584     0.0669  +14.5%   [0.0634, 0.0708]"),
    ("Under the label shift the cost falls from \\$1\\,990 to \\$1\\,821 per 1\\,000 orders, against \\$1\\,823",
     "s10_reweight", "    reweighted:           $1,821"),
    ("With no shift it moves from \\$866 to \\$832", "s10_reweight", "    reweighted:           $832"),
    ("The block rate falls from 0.0156 to 0.0063; BBSE estimates a fraud rate of 0.0051 against a true 0.0189",
     "s11_concept", "    fraud rate estimated 0.0051, true 0.0189"),
    ("the correction changes the cost from \\$1\\,506 to \\$1\\,501", "s11_concept",
     "    as trained $1,506, reweighted $1,501 per 1,000"),
    ("The AUC on matured labels is 0.850 and 0.862 on the first two checks, 0.824 on day~280 and 0.755 on day~295",
     "s12_labels_only", "      295  days 236-265  0.755        0.0159      0.0072"),
    ("0.824 on day~280", "s12_labels_only", "      280  days 221-250  0.824"),
    ("the estimate is 14.5\\,\\% too high", "s09_bbse_check", "x3       0.0584     0.0669  +14.5%"),
]
FIGCLAIMS = [
    ("The covariate shift stands out on the device", "ks_psi.csv",
     "8,device,0.0053,0.3021,0.0053,0.0018,0.00013,0.70179,0.00013,0.00001"),
]
ARITHMETIC = [
    ("the cost rises by $1\\,506 - 866 = \\$640$", 1506 - 866 == 640),
    ("The model blocks 2.8 times as often", round(0.0435 / 0.0156, 1) == 2.8),
    ("3.3 times. The truth is 2.8 times", round(0.0669 / 0.0205, 1) == 3.3 and round(0.0584 / 0.0205, 1) == 2.8),
    ("threshold is near 0.011", round(1.63 * math.sqrt(1 / 41737 + 1 / 44870), 3) == 0.011),
    ("more than four times the ``act'' threshold", 1.124 / 0.25 > 4),
    ("55 days after it began", 295 - 240 == 55),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "csv", "line"), FIGCLAIMS)
def test_figure_claim(phrase, csv, line):
    assert phrase in TEX, phrase
    assert line in (FIG / csv).read_text(encoding="utf8").splitlines(), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
