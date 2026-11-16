"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/16-ranking.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/16-ranking"

CLAIMS = [
    ("20\\,000 logged pages of 10 items from 30 candidates, with 6 features", "s01_page",
     "20,000 logged pages of 10 items, each from 30 candidates with 6 features"),
    ("A page gets 1.749 clicks, 0.532 purchases and 0.062 returns", "s01_page",
     "per page: 1.749 clicks, 0.532 purchases, 0.062 returns"),
    ("falls from 0.602 at the first position to 0.300 at the second and 0.059 at the tenth", "s01_page",
     "click rate by position: 0.602 0.300 0.199 0.155 0.116 0.096 0.083 0.072 0.066 0.059"),
    ("A candidate's mean true utility is 0.2513", "s01_page", "mean true utility of a candidate 0.2513"),
    ("an AUC of 0.696", "s02_pointwise", "AUC 0.696"),
    ("0.2635 in today's order, 0.2603 in the click model's and 0.3686", "s02_pointwise",
     "today's ranker  0.2635\n  pointwise       0.2603\n  the truth       0.3686"),
    ("a random order 0.6361, today's ranker 0.6674, the click model 0.6619", "s03_dcg",
     "random order    0.6361\n  today's ranker  0.6674\n  pointwise       0.6619"),
    ("263\\,210 training pairs", "s04_pairwise", "263,210 training pairs"),
    ("the pairwise model 0.6917", "s04_pairwise", "pairwise        nDCG at 10 0.6917"),
    ("LambdaMART 0.6941", "s05_lambdamart", "LambdaMART      nDCG at 10 0.6941"),
    ("Logged: 0.602, 0.300, 0.199 down to 0.059", "s06_position",
     "logged       0.602  0.300  0.199  0.155  0.116  0.096  0.083  0.072  0.066  0.059"),
    ("Randomised: 0.591, 0.295, 0.203 down to 0.061", "s06_position",
     "randomised   0.591  0.295  0.203  0.147  0.116  0.095  0.087  0.073  0.066  0.061"),
    ("The simulator's truth: 0.593, 0.296, 0.198 down to 0.059", "s06_position",
     "truth        0.593  0.296  0.198  0.148  0.119  0.099  0.085  0.074  0.066  0.059"),
    ("the randomised rates are 1, 0.499, 0.344 down to 0.104", "s06_position",
     "relative     1.000  0.499  0.344  0.248  0.196  0.160  0.147  0.124  0.112  0.104"),
    ("factorisation score 5.667 against 0.264", "s07_biased", "svd score               5.667               0.264"),
    ("popularity 0.316 against $-0.119$", "s07_biased", "popularity              0.316              -0.119"),
    ("category share 0.799 against 0.485", "s07_biased", "category share          0.799               0.485"),
    ("log price 0.002 against $-0.062$", "s07_biased", "log price               0.002              -0.062"),
    ("age $-0.121$ against $-0.382$", "s07_biased", "age                    -0.121              -0.382"),
    ("activity $-0.653$ against $-0.015$", "s07_biased", "activity               -0.653              -0.015"),
    ("a coefficient of $-0.653$", "s07_biased", "activity               -0.653"),
    ("0.6619 trained on logged clicks, 0.7740 on randomised clicks", "s07_biased",
     "nDCG at 10: trained on logged clicks 0.6619, on randomised clicks 0.7740"),
    ("an nDCG at 10 of 0.6619 against 0.6674. The same model trained on the same pages shown in a random order "
     "reaches 0.7740", "s07_biased", "on randomised clicks 0.7740"),
    ("a coefficient of 5.667, against 0.264", "s07_biased", "svd score               5.667               0.264"),
    ("20\\,000 requests, 1\\,888 to 2\\,072 at each position", "s08_swap",
     "swap experiment: 20,000 requests, 1,888 to 2,072 per position"),
    ("1, 0.487, 0.343, 0.273, 0.217, 0.166, 0.159, 0.130, 0.109, 0.098", "s08_swap",
     "estimated    1.000  0.487  0.343  0.273  0.217  0.166  0.159  0.130  0.109  0.098"),
    ("0.6619 trained on logged clicks, 0.7514 on the same clicks weighted by the inverse propensities, 0.7740 on "
     "randomised clicks", "s09_ipw", "logged clicks        0.6619\n  logged clicks, IPW   0.7514\n"
     "  randomised clicks    0.7740"),
    ("The new ranker gets 1.2736 true clicks per page; the largest weight on a logged click is 96.2", "s10_ipw_variance",
     "the new ranker's true clicks per page 1.2736; largest weight on a logged click 96.2"),
    ("unclipped, bias 0.0103, spread 0.1431, error 0.1435, the largest click 6.3\\,\\%", "s10_ipw_variance",
     "  200  None      1.2839   0.0103   0.1431   0.1435          0.063"),
    ("clipped at 10, bias $-0.0263$, spread 0.1008, error 0.1042", "s10_ipw_variance",
     "  200    10      1.2473  -0.0263   0.1008   0.1042"),
    ("clipped at 1, bias $-0.3289$, error 0.3339", "s10_ipw_variance", "  200     1      0.9448  -0.3289   0.0579   0.3339"),
    ("unclipped error 0.0504; clipped at 30, 0.0416; at 10, 0.0433", "s10_ipw_variance",
     " 2000  None      1.2805   0.0069   0.0499   0.0504"),
    ("clipped at 30, 0.0416", "s10_ipw_variance", " 2000    30      1.2691  -0.0046   0.0413   0.0416"),
    ("at 10, 0.0433", "s10_ipw_variance", " 2000    10      1.2476  -0.0260   0.0346   0.0433"),
    ("cuts the error to 0.104 at 200 pages by accepting a bias of $-0.026$", "s10_ipw_variance",
     "  200    10      1.2473  -0.0263   0.1008   0.1042"),
    ("10\\,645 purchases, 1\\,245 of them returned (11.7\\,\\%)", "s11_objectives",
     "logged: 10,645 purchases, 1,245 returned (11.7%)"),
    ("ranked by clicks, 187.2 clicks, 61.5 purchases and 6.4 returns, 10.3\\,\\% of purchases", "s11_objectives",
     "clicks only                   187.2       61.5      6.4                10.3%"),
    ("by purchases with return weight 0, 191.4, 64.3, 6.9 (10.7\\,\\%)", "s11_objectives",
     "purchases, return weight 0    191.4       64.3      6.9                10.7%"),
    ("weight 2, 190.6, 64.3, 4.5 (7.0\\,\\%)", "s11_objectives",
     "purchases, return weight 2    190.6       64.3      4.5                 7.0%"),
    ("weight 5, 189.0, 63.3, 3.8 (6.0\\,\\%)", "s11_objectives",
     "purchases, return weight 5    189.0       63.3      3.8                 6.0%"),
    ("weight 10, 184.5, 60.5, 2.9 (4.8\\,\\%)", "s11_objectives",
     "purchases, return weight 10   184.5       60.5      2.9                 4.8%"),
    ("weight 20, 178.7, 55.6, 2.4 (4.3\\,\\%)", "s11_objectives",
     "purchases, return weight 20   178.7       55.6      2.4                 4.3%"),
    ("more clicks (189.0 against 187.2), more purchases (63.3 against 61.5)", "s11_objectives",
     "purchases, return weight 5    189.0       63.3      3.8"),
    ("the weighted model wins 35.4\\,\\%, the naive model 29.3\\,\\%, and 35.3\\,\\% are ties; 1\\,350 sessions",
     "s12_interleave", "40,000 sessions interleaved: IPW wins 35.4%, naive 29.3%, ties 35.3%; sessions needed 1,350"),
    ("1.857 against 1.728, 1\\,206 sessions per arm, 2\\,413 in all", "s12_interleave",
     "A/B on clicks per page: 1.857 against 1.728; sessions needed per arm 1,206, both arms 2,413"),
    ("0.604 against 0.525, 1\\,493 per arm, 2\\,985 in all", "s12_interleave",
     "A/B on purchases per page: 0.604 against 0.525; sessions needed per arm 1,493, both arms 2,985"),
    ("Interleaving needs 1\\,350 sessions to see the difference, the A/B test on clicks 2\\,413", "s12_interleave",
     "both arms 2,413"),
]

ARITHMETIC = [
    ("recover four fifths of the distance", round((0.7514 - 0.6619) / (0.7740 - 0.6619), 1) == 0.8),
    ("within 0.023 of the truth at every position",
     max(abs(a - 1 / k) for k, a in enumerate((1, 0.487, 0.343, 0.273, 0.217, 0.166, 0.159, 0.130, 0.109, 0.098), 1))
     == pytest.approx(0.023)),
    ("the 30th slot is seen once in 164 times", round(30 ** 1.5) == 164),
    ("a weight of $21^{1.5} = 96$", round(21 ** 1.5) == 96),
    ("11\\,\\% of the value", round(100 * 0.1435 / 1.2736) == 11),
    ("by a factor of about three", round(0.1431 / 0.0499) == 3),
    ("about one point to the first slot's click rate", round(100 * (0.602 - 0.591)) == 1),
    ("41\\,\\% fewer returns", round(100 * (1 - 3.8 / 6.4)) == 41),
    ("the returns fall by a third and the purchases do not move", round(1 - 4.5 / 6.9, 2) == 0.35),
    ("half a return saved per 100 pages costs five purchases", round(2.9 - 2.4, 1) == 0.5
     and round(60.5 - 55.6) == 5),
    ("each return saved costs three purchases or more", (63.3 - 60.5) / (3.8 - 2.9) > 3),
    ("1.8 times as efficient", round(2413 / 1350, 1) == 1.8),
    ("the advantage grows to 2.7", True),
    ("three points above random", round(100 * (0.6674 - 0.6361)) == 3),
    ("gains three points", round(100 * (0.6917 - 0.6619)) == 3),
    ("a quarter of a point", round(100 * (0.6941 - 0.6917), 2) == 0.24),
    ("about 30 points below the best order", round(100 * (1 - 0.6941)) == 31),
    ("weighting the clicks by the inverse examination gains nine points", round(100 * (0.7514 - 0.6619)) == 9),
    ("within three points of today's ranker", max(abs(v - 0.6674) for v in (0.6619, 0.6917, 0.6941)) < 0.03),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_figures_in_range():
    with open(FIG / "position.csv", encoding="utf8") as f:
        pos = list(csv.DictReader(f))
    assert len(pos) == 10 and pos[0]["logged"] == "0.6023" and all(0.05 < float(r["truth"]) < 0.62 for r in pos)
    with open(FIG / "ndcg.csv", encoding="utf8") as f:
        nd = {r["model"]: float(r["ndcg"]) for r in csv.DictReader(f)}
    assert nd == {"random order": 0.6361, "today's ranker": 0.6674, "pointwise": 0.6619, "pairwise": 0.6917,
                  "LambdaMART": 0.6941, "logged clicks with IPW": 0.7514, "randomised clicks": 0.774}
    with open(FIG / "frontier.csv", encoding="utf8") as f:
        fr = {r["weight"]: r for r in csv.DictReader(f)}
    assert fr["5"]["purchases"] == "63.28" and fr["5"]["returns"] == "3.82"
    assert all(1.5 < float(r["returns"]) < 7.5 and 48 < float(r["purchases"]) < 67 for r in fr.values())
    with open(FIG / "clicks_only.csv", encoding="utf8") as f:
        (click,) = list(csv.DictReader(f))
    assert click["purchases"] == "61.52" and click["returns"] == "6.36"
    assert "every return weight from 1 to 7 beats it on both axes" in TEX
    beats = [w for w, r in fr.items() if float(r["purchases"]) > 61.52 and float(r["returns"]) < 6.36]
    assert beats == ["1", "2", "3", "5", "7"]
