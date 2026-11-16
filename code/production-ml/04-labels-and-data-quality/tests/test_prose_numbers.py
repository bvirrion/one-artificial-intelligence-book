"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/04-labels-and-data-quality.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/04-labels-and-data-quality"
NAIVE = "test: AUC 0.841, mean score 1.07%, true fraud rate 1.90%"
CB = "chargebacks   : AUC 0.868, mean 1.83%, digital 5.46%, other 1.39%"
TEAM = "+ review team : AUC 0.866, mean 2.16%, digital 8.29%, other 1.41%"
FLIPS = "+ random flips: AUC 0.850, mean 2.84%, digital 6.60%, other 2.38%"

CLAIMS = [
    ("its average score on the next weeks is 1.07\\,\\%", "s03_naive_train", NAIVE),
    ("against 1.90\\,\\% for the year so far", "s03_naive_train", NAIVE),
    ("Half the chargebacks arrive within 16.9 days and nine in ten within 35.6 days", "s01_delays",
     "percentiles 10/50/90/99: 7.0, 16.9, 35.6, 59.9"),
    ("after 7 days only 10.0\\,\\% are known", "s01_delays", "known within  7 days:  10.0%"),
    ("The last week's orders look 0.08\\,\\% fraudulent and are 2.10\\,\\%", "s02_rate_by_age",
     "0            0.08%  2.10%"),
    ("from eight weeks back the two rates agree", "s02_rate_by_age", "8            2.12%  2.11%"),
    ("Only 588 of the window's 838 frauds carry a label", "s03_naive_train",
     "training rows 44,615: labelled fraud 588, truly fraud 838"),
    ("The model's mean score is 1.07\\,\\% where the true rate is 1.90\\,\\%", "s03_naive_train", NAIVE),
    ("the AUC, 0.841, looks normal", "s03_naive_train", NAIVE),
    ("The labelled frauds, 884, now match the true ones, 880", "s04_mature",
     "training rows 43,085: labelled fraud 884, truly fraud 880"),
    ("The mean score is 1.87\\,\\% against 1.90\\,\\%, and the AUC rises to 0.848", "s04_mature",
     "test: AUC 0.848, mean score 1.87%, true fraud rate 1.90%"),
    ("the training rows have a fraud rate of 1.77\\,\\%", "s05_weighting",
     "weighted fraud in training 1.77%, weighted mean score on training rows 1.77%"),
    ("its mean score is 1.23\\,\\% and its AUC 0.846", "s05_weighting",
     "test: AUC 0.846, mean score 1.23%, true fraud rate 1.90%"),
    ("8.3\\,\\% of frauds are never charged back", "s01_delays", "frauds never charged back: 8.3%"),
    ("550 are wrong because of chargebacks, 315 because of the review team and 1\\,643 because of the random flips",
     "s06_noise", "random flip     : 1,643 wrong labels"),
    ("315 because of the review team", "s06_noise", "review team     :   315 wrong labels"),
    ("550 are wrong because of chargebacks", "s06_noise", "chargeback error:   550 wrong labels"),
    ("raises the digital orders' mean score from 5.46\\,\\% to 8.29\\,\\%, leaving the others at 1.41\\,\\%",
     "s07_noise_effect", TEAM),
    ("from 5.46\\,\\% to 8.29\\,\\%", "s07_noise_effect", CB),
    ("from 1.39\\,\\% to 2.38\\,\\% for the non-digital orders", "s07_noise_effect", FLIPS),
    ("from 0.868 to 0.866", "s07_noise_effect", TEAM),
    ("The threshold for ``good'' is 0.978 and for ``fraud'' 0.296", "s08_confident",
     "thresholds: t0 = 0.978, t1 = 0.296"),
    ("1\\,820 are confidently good; of the labels marked good, 413 are confidently fraud", "s08_confident",
     "1                  1820  1628"),
    ("413 are confidently fraud", "s08_confident", "0                122531   413"),
    ("Confident learning flags 2\\,233 labels, of which 72.7\\,\\% are wrong", "s09_found",
     "flags 2,233, of which wrong labels 72.7%"),
    ("It finds 1\\,259 of the 1\\,643 random flips", "s09_found", "random flip          384   1259"),
    ("364 of the 550 chargeback errors", "s09_found", "chargeback error     186    364"),
    ("none of the review team's 315", "s09_found", "review team          315      0"),
    ("610 are correct labels", "s09_found", "correct           158086    610"),
    ("The inferred minimum of the account age is $-0.903$ days: 95 orders", "s10_schema",
     "orders placed before their account existed: 95"),
    ("$-0.903$ days", "s10_schema", "'min': -0.903"),
    ("day 300 is valid", "s11_validate", "day 300: valid"),
    ("The training data breaks the reviewed rule on both ages", "s11_validate",
     "training data: card_age_days: range [-0.903, 1738.68] outside [0, inf]"),
    ("day 300's amounts range from 467 to 47\\,030, outside the schema's 1.64 to 1\\,339.87", "s12_validation_fail",
     "ValueError: day 300 rejected: amount: range [467, 47030] outside [1.64, 1339.87]"),
    ("Day 358, a week before the holiday, has twice the training share of digital orders: 15.5\\,\\% against 7.5\\,\\%",
     "s13_distribution", "day 358: valid; 1,179 orders; digital 15.5% (training 7.5%)"),
    ("Both days are valid", "s13_distribution", "day 300: valid; 823 orders; digital 9.6% (training 7.5%)"),
]
FIGCLAIMS = [
    ("the gap closes after about two months", "rate_by_age.csv", "8,2.125,2.105"),
    ("the true rate stays near 2\\,\\%", "rate_by_age.csv", "0,0.075,2.101"),
    ("Short gaps lack labels; long gaps are stale", "maturity.csv", "30,0.06131"),
    ("Short gaps lack labels; long gaps are stale", "maturity.csv", "0,0.06916"),
    ("Short gaps lack labels; long gaps are stale", "maturity.csv", "90,0.0637"),
    ("It also flags 610 correct labels, not drawn", "found.csv", "review team,315,0,315"),
]
ARITHMETIC = [
    ("a little more than half the true rate of 1.90\\,\\%", 0.5 < 1.07 / 1.90 < 0.6),
    ("close to their true 1.88\\,\\%", round(838 / 44615, 4) == 0.0188),
    ("The random flips cost 1.8 points of AUC", round(86.8 - 85.0, 1) == 1.8),
    ("The review team costs 0.2 points of AUC", round(86.8 - 86.6, 1) == 0.2),
    ("half again as risky as they are", round(8.29 / 5.46, 2) == 1.52),
    ("five times the review team's", round(1643 / 315, 1) == 5.2),
    ("It finds 76.6\\,\\% of random flips", round(1259 / 1643, 3) == 0.766),
    ("358 frauds that look like ordinary orders and 252 good orders", 358 + 252 == 610),
    ("1\\,820 and 413, are the examples confident learning flags", 1820 + 413 == 2233),
    ("clipped at 20 for the youngest orders", round(1 / 0.05) == 20),
    ("so that every order in it is at least 60 days old on day 300", 300 - 239 >= 60),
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
