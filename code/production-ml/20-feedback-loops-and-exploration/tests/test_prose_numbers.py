"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output; then the arithmetic the prose does on them, and the figures'
data against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/20-feedback-loops-and-exploration.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/20-feedback-loops-and-exploration"

CLAIMS = [
    ("Clicks per slate fall from 1.768 on night 0 to 1.544 on night 59, and the slates' "
     "value from 0.567 of the best to 0.435", "s01_loop", "0              1.768"
     "                             0.567"),
    ("from 0.567 of the best to 0.435", "s01_loop",
     "59              1.544                             0.435"),
    ("0.897 times the clicks of the first ten", "s01_loop",
     "clicks, last ten nights against the first ten: 0.897"),
    ("the top tenth of items has 0.588 of them, Gini 0.677", "s02_concentration",
     "organic views, days 0-59: top tenth of items 0.588, gini 0.677"),
    ("the top tenth has 0.998, 0.113 of the items are shown, Gini 0.962",
     "s02_concentration", "0       0.998         0.113        0.113         0.962"),
    ("Night 59: 0.906, 0.155 shown that night, 0.178 ever, Gini 0.933",
     "s02_concentration", "59       0.906         0.155        0.178         0.933"),
    ("1\\,643 of the 2\\,000 items were never shown", "s03_truth",
     "items never shown in 60 nights: 1,643 of 2,000"),
    ("0.513 of users' ten best items are among them", "s03_truth",
     "users' ten best items that were never shown: 0.513"),
    ("547 of them are among some user's ten best", "s03_truth",
     "never-shown items among some user's ten best: 547"),
    ("recall at 10 of 1.000 and true value 0.440", "s03_truth",
     "the loop's, on its own clicks                              1.000        0.440"),
    ("the model never retrained since day 60, 0.548 and 0.406", "s03_truth",
     "never retrained, days 0-59                                 0.548        0.406"),
    ("ALS on the organic views of days 0 to 119, 0.368 and 0.482", "s03_truth",
     "organic views, days 0-119                                  0.368        0.482"),
    ("Night 0: 0.988 of slots on the popular tenth, which holds 0.307 of users' ten best "
     "items; two users' slates have 0.142 of their items in common, their ten best items "
     "0.057", "s04_homogeneous", "0                    0.988                0.307"
     "              0.142                  0.057"),
    ("Night 59: 0.858 of slots on the popular tenth, best items 0.303; slates in common "
     "0.059, best items 0.052", "s04_homogeneous", "59                    0.858"
     "                0.303              0.059                  0.052"),
    ("Greedy: 1.597 clicks per slate, value 0.440 of the best, top tenth 0.906, 0.178 of "
     "items ever shown, 0.858 of slots on popular items, overlap 0.059", "s05_epsilon",
     "greedy           1.597   0.440     0.906   0.178     0.858    0.059"),
    ("Epsilon 0.05: 1.577, 0.433, 0.874, 1.000, 0.819, 0.053", "s05_epsilon",
     "epsilon 0.05     1.577   0.433     0.874   1.000     0.819    0.053"),
    ("Thompson: 1.591, 0.457, 0.616, 0.997, 0.464, 0.027", "s06_thompson",
     "thompson         1.591   0.457     0.616   0.997     0.464    0.027"),
    ("Epsilon 0.05: clicks per slate $-0.031$ over nights 0 to 9 and $-0.020$ over 50 to "
     "59; value $-0.0131$, $-0.0071$, and $-0.0105$", "s07_cost",
     "epsilon 0.05     -0.031    -0.020   -0.0131   -0.0071   -0.0105"),
    ("Thompson: $-0.082$ and $-0.006$ clicks; value $-0.0352$, $+0.0170$, and $-0.0087$",
     "s07_cost", "thompson         -0.082    -0.006   -0.0352    0.0170   -0.0087"),
    ("ahead on ten-night means from nights 32 to 41 on", "s07_cost",
     "ahead on ten-night means from nights 32-41 on"),
    ("20\\,000 impressions with a click rate of 0.5885; 0.400 show the model's top item",
     "s08_propensity", "20,000 impressions of the featured slot, click rate 0.5885"),
    ("0.400 show the model's top item", "s08_propensity",
     "shown the model's top item: 0.400"),
    ("0.0000, 0.0004, 0.1569, 0.6822, 0.9998", "s08_propensity",
     "0, 10, 50, 90, 100 %: 0.0000 0.0004 0.1569 0.6822 0.9998"),
    ("is 1\\,054\\,354; an explored item under epsilon-greedy at 0.05 would have weight "
     "37\\,940", "s08_propensity",
     "largest weight 1 / propensity: 1,054,354; an explored item under epsilon 0.05: 37,940"),
    ("8\\,001 matching impressions, IPS 0.6174, truth 0.6276", "s09_ips",
     "top item, current model        8,001    0.6174    0.6276"),
    ("5\\,165 matches, IPS 0.6917, truth 0.6354", "s09_ips",
     "top item, 32 factors           5,165    0.6917    0.6354"),
    ("85\\,139.7844 and 0.4112", "s09_ips",
     "top item, current model                     85139.7844"),
    ("85\\,139.7844 and 0.4112", "s09_ips",
     "top item, 32 factors                            0.4112"),
    ("the logger's click rate is 0.6189", "s10_no_support",
     "the logging policy's own click rate: 0.6189"),
    ("9\\,417 matches, IPS 0.6150, truth 0.6276; the 32-factor model's: 6\\,269, 0.6221, "
     "0.6354", "s10_no_support", "top item, current model        9,417    0.6150    0.6276"),
    ("6\\,269, 0.6221, 0.6354", "s10_no_support",
     "top item, 32 factors           6,269    0.6221    0.6354"),
    ("45 matches, IPS 0.2298, truth 0.6591", "s10_no_support",
     "matches 45, IPS 0.2298, truth 0.6591"),
    ("0.425 of users; its truth there is 0.6773, elsewhere 0.6456", "s10_no_support",
     "above 0 for 0.425 of users; truth there 0.6773, elsewhere 0.6456"),
    ("IPS has mean 0.6139 and standard deviation 0.0328, from 0.5677 to 0.6887",
     "s11_snips", "IPS         0.6139 0.0328 0.5677 0.6887"),
    ("SNIPS 0.6325 and 0.0273, from 0.5523 to 0.6831", "s11_snips",
     "SNIPS       0.6325 0.0273 0.5523 0.6831"),
    ("the truth 0.6346 and 0.0032", "s11_snips", "truth       0.6346 0.0032"),
    ("The mean weight is 0.9712, with standard deviation 0.0466", "s11_snips",
     "mean weight 0.9712 0.0466 0.9222 1.0813"),
]


def seeds():
    text = (OUT / "s11_snips.txt").read_text(encoding="utf8")
    return [[float(v) for v in line.split()[2:]] for line in text.splitlines()
            if line.startswith("seed ")]


ARITHMETIC = [
    ("The loop loses a quarter of its value", 0.22 < 1 - 0.435 / 0.567 < 0.26),
    ("and a tenth of its clicks", round(1 - 0.897, 1) == 0.1),
    ("89\\,\\% of the items are not shown at all", round(100 * (1 - 0.113)) == 89),
    ("82\\,\\% of the catalogue has never been on a screen", round(100 * (1 - 0.178)) == 82),
    ("popularity bias by a factor of three", round(0.988 / 0.307) == 3),
    ("two and a half times what their tastes share", round(0.142 / 0.057, 1) == 2.5),
    ("recalls 37\\,\\% of those clicks", round(100 * 0.368) == 37),
    ("a little less than half of the way", 0.4 < (0.440 - 0.406) / (0.482 - 0.406) < 0.5),
    ("by 0.7 points over the last ten nights", round(100 * (0.440 - 0.433), 1) == 0.7),
    ("examined 29\\,\\% of the time on average",
     round(100 * sum(1 / k for k in range(1, 11)) / 10) == 29),
    ("the 3\\,000 clicks on its own picks", round((3_096 - 111) / 1_000) == 3),
    ("62\\,\\% of the slots instead of 91\\,\\%, popular items 46\\,\\% instead of 86\\,\\%",
     (round(61.6), round(90.6), round(46.4), round(85.8)) == (62, 91, 46, 86)),
    ("share 2.7\\,\\% of their items", round(100 * 0.027, 1) == 2.7),
    ("pays 3.5 points of value and 0.08 clicks per slate", round(100 * 0.0352, 1) == 3.5
     and round(0.082, 2) == 0.08),
    ("earns 1.7 points over the last ten", round(100 * 0.0170, 1) == 1.7),
    ("at $-0.9$ points", round(100 * -0.0087, 1) == -0.9),
    ("2.6 points ahead over sixty", round(100 * (0.5164 - 0.4901), 1) == 2.6),
    ("against the logger's 0.5885, 6\\,\\% fewer", round(100 * (1 - 0.5885 / 0.6276)) == 6),
    ("and one has $10^{-6}$", round(1e6 / 1_054_354, 2) == 0.95),
    ("the number of launched items over $\\varepsilon$", round(37_940 * 0.05) == 1_897),
    ("reads the current model 1 point low and overestimates the new one by 5.6 points",
     round(100 * (0.6276 - 0.6174)) == 1 and round(100 * (0.6917 - 0.6354), 1) == 5.6),
    ("the truth is a gain of 0.8 points", round(100 * (0.6354 - 0.6276), 1) == 0.8),
    ("an estimate of 85\\,140 clicks per impression", round(85139.7844) == 85_140),
    ("For 57.5\\,\\% of users", round(100 * (1 - 0.425), 1) == 57.5),
    ("0.288 here", round(0.425 * 0.6773, 3) == 0.288),
    ("below the truth on 15 of the 20 days", sum(i < t for i, _, t in seeds()) == 15),
    ("its mean is 2 points low", round(100 * (0.6346 - 0.6139)) == 2),
    ("below the truth on 10 days of 20", sum(s < t for _, s, t in seeds()) == 10),
    ("its mean is 0.2 points below", round(100 * (0.6346 - 0.6325), 1) == 0.2),
    ("a spread of about 3 points, ten times the truth's",
     round(100 * 0.0328) == 3 and 8 < 0.0273 / 0.0032 < 11),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    conc, value = rows("concentration.csv"), rows("value.csv")
    assert len(conc) == len(value) == 60
    assert conc[0]["greedy"].startswith("0.998") and conc[59]["greedy"] == "0.9064"
    assert conc[0]["thompson"] == "0.8503" and conc[59]["thompson"] == "0.6159"
    assert ("Thompson sampling spreads the slots from the first night, 0.850, and ends at "
            "0.616") in TEX
    assert round(float(value[0]["greedy"]), 3) == 0.567
    assert round(float(value[59]["greedy"]), 3) == 0.435
    est = rows("estimates.csv")
    assert [[float(r["ips"]), float(r["snips"]), float(r["truth"])] for r in est] == seeds()
