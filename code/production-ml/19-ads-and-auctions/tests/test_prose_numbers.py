"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output; then the arithmetic the prose does on them, and the figures'
data against the outputs."""
import csv
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/19-ads-and-auctions.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/19-ads-and-auctions"
sys.path.insert(0, str(HERE / "steps"))

CLAIMS = [
    ("400\\,000 impressions, 22\\,209 clicks, a click-through rate of 5.55\\,\\%",
     "s01_impressions", "400,000 impressions, 22,209 clicks: click-through rate 5.55%"),
    ("by slot 9.02\\,\\%, 4.62\\,\\% and 3.04\\,\\%", "s01_impressions",
     "by slot: 1: 9.02%, 2: 4.62%, 3: 3.04%"),
    ("the three biggest have 22.4\\,\\% of the impressions between them, the ten smallest "
     "11.0\\,\\%", "s01_impressions",
     "the 3 biggest advertisers have 22.4% of the impressions, the 10 smallest 11.0%"),
    ("121 of the 1\\,500 listings were shown fewer than 20 times", "s01_impressions",
     "1,500 listings shown, 121 of them fewer than 20"),
    ("1\\,872 distinct features, 1\\,500 of them listings and 300 crossed pairs",
     "s02_hashing", "1,872 distinct features: adv 30, adv_query 300, device 3, hour 24, "
     "listing 1,500"),
    ("at $2^{12}$, 889 do; at $2^{18}$, six", "s02_hashing",
     "2^12 buckets:  1,394 used,   889 features share a bucket"),
    ("$2^{18}$ buckets leave six features sharing", "s02_hashing",
     "2^18 buckets:  1,869 used,     6 features share a bucket"),
    ("Log loss of the mean, 0.2113", "s03_logreg", "log loss 0.2113"),
    ("log loss 0.1943, AUC 0.7201, predicted over true clicks by advertiser from 0.865 to "
     "1.172", "s03_logreg", "2^18: log loss 0.1943, AUC 0.7201, predicted over true clicks "
     "by advertiser from 0.865 to 1.172"),
    ("At $2^8$: 0.1955, 0.7129, from 0.907 to 1.456", "s03_logreg",
     "2^8: log loss 0.1955, AUC 0.7129, predicted over true clicks by advertiser from 0.907 "
     "to 1.456"),
    ("Advertiser 24, with 0.98\\,\\% of the impressions, is predicted at 1.46 times",
     "s03_logreg", "worst at 2^8: adv=24, 0.98% of impressions, predicted at 1.46 times"),
    ("\\texttt{adv\\_query=24\\_kitchen} shares a bucket with \\texttt{listing=901}",
     "s03_logreg", "adv_query=24_kitchen (3,359 times) shares its bucket with listing=901"),
    ("1\\,869 nonzero weights, log loss 0.1943, AUC 0.7201", "s04_ftrl",
     "batch logistic regression: 1,869 nonzero weights, log loss 0.1943, AUC 0.7201"),
    ("1\\,869, 1\\,304, 638 and 195 nonzero weights", "s04_ftrl",
     "l1 = 10.0         195"),
    ("test log loss 0.1941, 0.1942, 0.1943 and 0.1946", "s04_ftrl",
     "l1 =  3.0         638   0.2068    0.1992    0.1989        0.1943  0.7199"),
    ("it is 0.2036 over the first 10\\,000 rows and 0.1985 over the whole stream",
     "s04_ftrl", "l1 =  0.0       1,869   0.2036    0.1985    0.1985        0.1941"),
    ("Held-out days: log loss 0.1943, AUC 0.7199. Day~5: 0.1973 and 0.7183",
     "s05_calibration", "day 5:         log loss 0.1973, AUC 0.7183"),
    ("867 predicted clicks against 722, a ratio of 1.201, $z = -4.9$, against 1.073",
     "s05_calibration", "18                      867     722  1.201   -4.9            1.073"),
    ("at 0.892 and $z = 3.1$, and was at 0.864", "s05_calibration",
     "13                      662     742  0.892    3.1            0.864"),
    ("the expected surplus peaks at a bid of 0.80, at 0.1704", "s06_second_price",
     "best bid 0.80, surplus 0.1704"),
    ("the surplus peaks at a bid of 0.53, at 0.1706", "s07_first_price",
     "best bid 0.53, surplus 0.1706"),
    ("Bidding the value earns 0", "s07_first_price",
     "bidding the value 0.8 in first price: surplus 0.0000"),
    ("bidding two thirds of the value earns 0.1260 against 0.1704", "s07_first_price",
     "surplus 0.1260 against 0.1704 for the value"),
    ("second price 0.4998, first price 0.4996", "s07_first_price",
     "second price 0.4998 (truthful bids), first price 0.4996 (shaded bids)"),
    ("advertisers 19, 29 and 9 win, paying \\$1.58, \\$0.59 and \\$0.33 per click",
     "s08_gsp", "slots won by [19 29  9], prices per click [1.58 0.59 0.33]"),
    ("191.9 clicks, revenue \\$170.86, advertisers' surplus \\$157.71", "s08_gsp",
     "per 1,000 searches: 191.9 clicks, revenue $170.86, advertisers' surplus $157.71"),
    ("In 71.4\\,\\% of searches some advertiser gains", "s08_gsp",
     "gains by not bidding its value: 71.4%"),
    ("advertiser 29 earns \\$0.0152 in slot 3 at a bid of 0.70 of its value, against "
     "\\$0.0112 in slot 2", "s08_gsp", "bids 0.70 of it: slot 3, price $0.48 per click, "
     "surplus $0.0152"),
    ("ranks first on bid times pCTR, 0.1976", "s08_gsp",
     "bid x pCTR [0.1031 0.1976 0.1218 0.0639 0.0317 0.0837]"),
    ("$0.1218/0.0769 = \\$1.58$", "s08_gsp", "pCTR [0.2514 0.0769 0.174  0.038"),
    ("Advertiser 29, second, pays \\$0.59", "s08_gsp",
     "bids its value: slot 2, price $0.59 per click, surplus $0.0112"),
    ("1.207 as served, 1.040 recalibrated", "s09_miscalibrated",
     "as served 1.207, recalibrated 1.040"),
    ("as served: 189.9 clicks, revenue \\$173.57, surplus \\$20.09 for advertiser 18 and "
     "\\$134.26 for the others; 387 slots for advertiser 18 at \\$1.37 per click",
     "s09_miscalibrated", "pCTR as served        189.9   173.57           20.09   134.26"
     "            387   1.37"),
    ("Recalibrated: 191.9, \\$170.86, \\$17.83, \\$139.87; 359 slots at \\$1.44",
     "s09_miscalibrated", "recalibrated          191.9   170.86           17.83   139.87"
     "            359   1.44"),
    ("True rates: 197.8, \\$170.32, \\$16.98, \\$144.60; 338 slots at \\$1.44",
     "s09_miscalibrated", "true rates            197.8   170.32           16.98   144.60"
     "            338   1.44"),
    ("\\$170.86 without a reserve, peaks at \\$172.06 with a reserve of \\$0.50, and falls "
     "to \\$105.85 at \\$2.50, where 47.0\\,\\% of searches show an ad and 18.5\\,\\% of "
     "slots are filled", "s10_reserve",
     "$2.50               105.85     42.2             47.0%          18.5%"),
    ("clicks fall from 191.9 to 186.8 at \\$0.50", "s10_reserve",
     "$0.50               172.06    186.8            100.0%          99.9%"),
    ("One slot, second price: 121.0 clicks, revenue \\$113.10, surplus \\$133.39",
     "s11_ledger", "one slot, second price    121.0    113.10                 133.39"),
    ("GSP with a reserve of \\$0.50: 186.8, \\$172.06, \\$155.40", "s11_ledger",
     "GSP, reserve $0.50        186.8    172.06                 155.40   327.47"),
    ("GSP on the pCTR as served: 189.9, \\$173.57, \\$154.36", "s11_ledger",
     "GSP, pCTR as served       189.9    173.57                 154.36   327.93"),
    ("GSP on the true rates: 197.8, \\$170.32, \\$161.58", "s11_ledger",
     "GSP, true rates           197.8    170.32                 161.58   331.90"),
    ("highest on the true rates, \\$331.90", "s11_ledger", "331.90"),
]

ARITHMETIC = [
    ("fall as $1 : 0.51 : 0.34$", round(4.62 / 9.02, 2) == 0.51
     and round(3.04 / 9.02, 2) == 0.34),
    ("the table is 140 times larger", round(2**18 / 1872) == 140),
    ("log loss is 8\\,\\% below the mean's", round(100 * (1 - 0.1943 / 0.2113)) == 8),
    ("a third of them", 0.3 < 638 / 1869 < 0.35),
    ("its clicks a sixth below", round(1 - 1 / 1.2, 3) == round(1 / 6, 3)),
    ("wins 28 more slots per 1\\,000 searches", 387 - 359 == 28),
    ("it gains \\$2.26 of surplus", round(20.09 - 17.83, 2) == 2.26),
    ("The other advertisers lose \\$5.61", round(139.87 - 134.26, 2) == 5.61),
    ("Users get 2.0 fewer clicks", round(191.9 - 189.9, 1) == 2.0),
    ("The shop collects \\$2.71 more", round(173.57 - 170.86, 2) == 2.71),
    ("the true rates would add six more clicks", round(197.8 - 191.9) == 6),
    ("The best reserve adds \\$1.20 per 1\\,000 searches, 0.7\\,\\%, and costs 5.1 clicks,"
     " 2.7\\,\\% of them", round(172.06 - 170.86, 2) == 1.20
     and round(100 * 1.20 / 170.86, 1) == 0.7 and round(191.9 - 186.8, 1) == 5.1
     and round(100 * 5.1 / 191.9, 1) == 2.7),
    ("Two more slots add 71 clicks, \\$58 of revenue and \\$24 of surplus",
     round(191.9 - 121.0) == 71 and round(170.86 - 113.10) == 58
     and round(157.71 - 133.39) == 24),
    ("by bidding 0.49 instead of 0.70", round(0.70 * 0.70, 2) == 0.49),
    ("two thirds of the clicks at \\$0.48 instead of \\$0.59", True),
    ("Both peaks are near 0.17", abs(0.1704 - 0.17) < 0.001 and abs(0.1706 - 0.17) < 0.001),
    ("which peaks at $b = 2v/3$", round(2 * 0.8 / 3, 2) == 0.53),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_simulator_facts():
    """What the prose says of the generated shop that no step prints."""
    import adshop

    t = adshop.impressions(400_000, seed=1)
    share = t.adv.value_counts(normalize=True)
    assert "the fifth biggest with 6.7\\,\\% of the impressions" in TEX
    assert list(share.index).index(adshop.PLANTED) == 4 and round(100 * share[18], 1) == 6.7
    assert 901 // adshop.LISTINGS == adshop.PLANTED
    kitchen = t[(t.adv == 24) & (t["query"] == "kitchen")].click.mean()
    assert "clicked about three times as often" in TEX
    assert 2.5 < t[t.listing == 901].click.mean() / kitchen < 3.5


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    sim = {r["bid"]: r for r in rows("surplus_sim.csv")}
    assert sim["0.80"]["second"] == "0.1704" and sim["0.50"]["first"] == "0.1687"
    for r in rows("surplus.csv"):  # the formulas agree with the simulation to 0.002
        if r["bid"] in sim:
            assert abs(float(r["second"]) - float(sim[r["bid"]]["second"])) < 0.002
            assert abs(float(r["first"]) - float(sim[r["bid"]]["first"])) < 0.002
    rel = rows("reliability.csv")
    assert [r["group"] for r in rel] == ["planted"] * 6 + ["others"] * 6
    assert all(float(r["obs"]) < float(r["pred"]) for r in rel[:6])
    res = {r["reserve"]: r for r in rows("reserve.csv")}
    assert res["0.50"]["revenue"] == "172.06" and res["2.50"]["filled"] == "18.5"
