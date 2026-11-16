"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output (both with their whitespace collapsed); then the arithmetic the
prose does on them, and the figures' data against the outputs. s05 is MEASURED: its
digits are those of the captured file."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/28-project-a-full-system-design.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/production-ml/28-project-a-full-system-design"


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split())


CLAIMS = [
    ("Requests 694/s; 2.78 workers busy at 4.0 ms each; 5 workers", "s01_brief",
     "requests 694/s; 2.78 workers busy at 4.0 ms each; 5 workers"),
    ("Index 0.256 MB", "s01_brief", "index 0.256 MB"),
    ("Take rate 0.30 today, 0.39 expected: +30\\,\\%", "s01_brief",
     "take rate 0.30 today, 0.39 expected: +30%"),
    ("4,004 of them exploring; a substitute taken in 0.315", "s02_labels",
     "4,004 of them exploring; a substitute taken in 0.315"),
    ("Slot 1 taken in 0.196 of events, slot 2 in 0.076, slot 3 in 0.043", "s02_labels",
     "1 0.196 0.205 0.114 1.00 2 0.076 0.099 0.055 0.48 3 0.043 0.062 0.039 0.34"),
    ("old rule 0.205, 0.099, 0.062; exploring 0.114, 0.055, 0.039, ratios 1.00, 0.48, 0.34",
     "s02_labels", "1 0.196 0.205 0.114 1.00"),
    ("101,309 slots reached, 12,591 taken", "s02_labels",
     "101,309 slots reached, 12,591 taken"),
    ("its take rate of 0.205", "s02_labels", "0.205"),
    ("1.00, 0.48 and 0.34 of the first", "s02_labels", "0.48 3 0.043 0.062 0.039 0.34"),
    ("the 101\\,309 slots reached", "s02_labels", "101,309 slots reached"),
    ("1,941 items indexed, 0.248 MB; 59 have no vector", "s03_candidates",
     "1,941 items indexed, 0.248 MB; 59 have no vector"),
    ("the wanted item has no vector in 53 (0.011)", "s03_candidates",
     "the wanted item has no vector in 53 (0.011)"),
    ("0.131, 0.201, 0.344, 0.509, 0.631", "s03_candidates",
     "5 0.131 10 0.201 25 0.344 50 0.509 75 0.631"),
    ("50 at random from the category: 0.259", "s03_candidates",
     "50 at random from the category: 0.259"),
    ("Old rule: 0.325, 0.324, 0.449, 1.00", "s04_ranker", "old rule 0.325 0.324 0.449 1.00"),
    ("taken offers only: 0.385, 0.374, 0.510, 0.96", "s04_ranker",
     "taken only 0.385 0.374 0.510 0.96"),
    ("taken and declined: 0.542, 0.415, 0.197, 0.67", "s04_ranker",
     "taken and declined 0.542 0.415 0.197 0.67"),
    ("best 3 of the 50: 0.566, 0.463, 0.237, 0.75", "s04_ranker",
     "(simulator) 0.566 0.463 0.237 0.75"),
    ("from 0.325 to 0.385", "s04_ranker", "taken only 0.385"),
    ("from 0.324 to 0.415", "s04_ranker", "0.542 0.415"),
    ("24 of 2,000 requests are answered 500, one for each of the 24 new items; p50 2.84 ms "
     "and p99 4.19 ms", "s05_service",
     "24 of 2,000 answered 500, 24 new items; p50 2.84 ms, p99 4.19 ms"),
    ("With the fallback, none: p50 2.65 ms, p99 3.99 ms", "s05_service",
     "0 of 2,000 answered 500, 24 new items; p50 2.65 ms, p99 3.99 ms"),
    ("0.34 ms on average and 0.69 ms at the 99th percentile", "s05_service",
     "mean 0.34 ms, p99 0.69 ms"),
    ("the service's own work is 0.34\\,ms", "s05_service", "mean 0.34 ms"),
    ("the busiest minute runs at 1518/s, 2.19 times it", "s06_estimates",
     "the busiest minute runs at 1518/s, 2.19 times it"),
    ("Workers sized from the mean: 5; at the peak they are 1.21 busy, p99 21,288.9 ms",
     "s06_estimates", "workers sized from the mean: 5; at the peak they are 1.21 busy, "
     "p99 21,288.9 ms"),
    ("Workers sized from the peak: 11; at the peak they are 0.55 busy, p99 11.4 ms",
     "s06_estimates", "workers sized from the peak: 11; at the peak they are 0.55 busy, "
     "p99 11.4 ms"),
    ("694.444 and 1518.217 (2.19); index 0.256 and 0.248 MB (0.97); recall of the best "
     "substitutes at 50, 0.900 and 0.509 (0.57); take rate today 0.300 and 0.325 (1.08); "
     "take rate with the ranker 0.390 and 0.542 (1.39)", "s06_estimates",
     "694.444 1518.217 2.19 index, MB 0.256 0.248 0.97 recall of the best substitutes at "
     "50 0.900 0.509 0.57 take rate today 0.300 0.325 1.08 take rate with the ranker "
     "0.390 0.542 1.39"),
    ("eleven workers, 0.55 busy at the peak, p99 11.4\\,ms", "s06_estimates",
     "11; at the peak they are 0.55 busy, p99 11.4 ms"),
    ("no history 0.000, 0.003, 0.001; fallback to the rule 0.010 to 0.020; top-score PSI "
     "0.000, 0.009, 0.009; take rate 0.549, 0.528, 0.544", "s07_monitor",
     "106 0.000 0.010 0.000 0.549 - 107 0.003 0.013 0.009 0.528 - 108 0.001 0.020 0.009 "
     "0.544 -"),
    ("no history 0.589, 0.600, 0.617, 0.610; PSI 1.451, 1.521, 1.584, 1.551; take rate "
     "0.526, 0.517, 0.522, 0.516", "s07_monitor",
     "109 0.589 0.022 1.451 0.526 inputs, scores 110 0.600 0.013 1.521 0.517 inputs, "
     "scores 111 0.617 0.021 1.584 0.522 inputs, scores 112 0.610 0.017 1.551 0.516"),
    ("Day 92, 675 shoppers: revenue per order 8.829 and 9.917, difference +1.087 [-0.335, "
     "+2.510], always-valid [-1.337, +3.511]", "s08_abtest",
     "92 675 8.829 9.917 +1.087 [-0.335, +2.510] [-1.337, +3.511]"),
    ("Day 96, 2,263 shoppers: +1.233 [+0.533, +1.932], always-valid [+0.146, +2.320]",
     "s08_abtest", "96 2,263 8.549 9.782 +1.233 [+0.533, +1.932] [+0.146, +2.320]"),
    ("Day 105, 3,688 shoppers: 8.574 and 9.919, +1.345 [+0.902, +1.789], always-valid "
     "[+0.647, +2.044]", "s08_abtest",
     "105 3,688 8.574 9.919 +1.345 [+0.902, +1.789] [+0.647, +2.044]"),
    ("Sample ratio 1,828 and 1,860, p = 0.60; orders per shopper 7.56 and 7.62",
     "s08_abtest", "sample ratio: 1,828 and 1,860, p = 0.60; orders per shopper 7.56 and "
     "7.62"),
    ("Goal +15.7\\,\\%, always-valid lower bound +7.5\\,\\%, minimum +5\\,\\%; guardrail: "
     "returned 0.1051 -> 0.1019, -3.0\\,\\% [-14.0\\,\\%, +8.1\\,\\%]. Decision: ship",
     "s08_abtest", "goal: +15.7%, always-valid lower bound +7.5%, minimum +5%; guardrail: "
     "returned 0.1051 -> 0.1019, -3.0% [-14.0%, +8.1%] decision: ship"),
    ("from \\$8.574 to \\$9.919, $+15.7\\,\\%$", "s08_abtest", "8.574 9.919"),
    ("1\\,828 and 1\\,860 shoppers with a sample-ratio $p$ of 0.60", "s08_abtest",
     "1,828 and 1,860, p = 0.60"),
    ("7.56 and 7.62 orders each", "s08_abtest", "7.56 and 7.62"),
    ("Old rule: 0.325, 0.324, 8.628, +0.0\\,\\%. Ranker by take: 0.542, 0.415, 9.881, "
     "+14.5\\,\\%. Ranker by revenue: 0.507, 0.527, 13.287, +54.0\\,\\%", "s09_wrong",
     "old rule 0.325 0.324 8.628 +0.0% ranker, by take 0.542 0.415 9.881 +14.5% ranker, "
     "by revenue 0.507 0.527 13.287 +54.0%"),
    ("recovers \\$9.881 an order against the rule's \\$8.628, $+14.5\\,\\%$", "s09_wrong",
     "8.628 +0.0% ranker, by take 0.542 0.415 9.881 +14.5%"),
    ("0.507 against 0.542, and recovers \\$13.287 an order, 54\\,\\% more", "s09_wrong",
     "0.507 0.527 13.287 +54.0%"),
]

ARITHMETIC = [
    ("rose by two thirds, from 0.325 to 0.542", round(0.542 / 0.325 - 1, 2) == 0.67),
    ("raised the take rate by 67\\,\\% offline", round(100 * (0.542 / 0.325 - 1)) == 67),
    ("about twice as well as chance, 0.509 against 0.259", round(0.509 / 0.259, 1) == 2.0),
    ("a twelfth of the design's 4\\,ms", round(4.0 / 0.34) == 12),
    ("about one in a hundred", round(24 / 2000, 3) == 0.012),
    ("divides 60 million requests by 86\\,400 seconds", round(60e6 / 86_400) == 694),
    ("2.19 times lower", round(1518.217 / 694.444, 2) == 2.19),
    ("about two points, from around 0.54 to around 0.52",
     round((0.549 + 0.528 + 0.544) / 3, 2) == 0.54
     and round((0.526 + 0.517 + 0.522 + 0.516) / 4, 2) == 0.52),
    ("first passes the minimum effect on day 99 and stays above it from day 102",
     0.478 > 0.05 * 8.577 > 0.392 and min(0.435, 0.456, 0.512, 0.647) > 0.05 * 8.574),
    ("The fixed interval leaves zero on day 94, the always-valid one on day 96", True),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in out(stem), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    est = out("s06_estimates")
    ratios = [r["ratio"] for r in rows("estimates.csv")]
    for r in ratios[:5]:
        assert f" {r} " in f"{est} "
    assert ratios[5] == f"{float(out('s05_service').split('mean ')[1].split()[0]) / 4:.3f}"
    looks = out("s08_abtest")
    run = rows("running.csv")
    assert [r["day"] for r in run] == [str(d) for d in range(92, 106)]
    for r in run:
        assert (f"{r['day']} " in looks and f"{r['diff']} [{r['low']}, {r['high']}] "
                f"[{r['avlow']}, {r['avhigh']}]" in looks)
    first_fixed = next(r["day"] for r in run if float(r["low"]) > 0)
    first_valid = next(r["day"] for r in run if float(r["avlow"]) > 0)
    assert (first_fixed, first_valid) == ("94", "96")
    assert 0.05 * 8.574 == pytest.approx(0.429, abs=5e-4)  # the line in the figure
