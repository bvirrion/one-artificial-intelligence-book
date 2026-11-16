"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output (both with their whitespace collapsed); then the arithmetic the
prose does on them, and the figure's data against the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/27-ml-system-design.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/production-ml/27-ml-system-design"


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split())


CLAIMS = [
    ("Fraud check: 1.2 M requests a day, mean 13.9 req/s, peak at 3 times the mean 41.7",
     "s02_qps", "fraud check 1.2 M requests a day, mean 13.9 req/s, peak x3.0: 41.7"),
    ("Home feed: 160.0 M a day, mean 1\\,851.9, peak at 2.5 times 4\\,629.6", "s02_qps",
     "home feed 160.0 M requests a day, mean 1851.9 req/s, peak x2.5: 4629.6"),
    ("Assistant retrieval: 6.0 M a day, mean 69.4, peak at 4 times 277.8", "s02_qps",
     "assistant retrieval 6.0 M requests a day, mean 69.4 req/s, peak x4.0: 277.8"),
    ("Fraud features per customer 24.00 GB", "s03_storage", "per customer 24.00 GB"),
    ("float32 12.80 GB, int8 3.20 GB; user embeddings 5.12 GB", "s03_storage",
     "float32 12.80 GB feed: item embeddings, int8 3.20 GB feed: user embeddings, "
     "float32 5.12 GB"),
    ("chunk vectors 2.46 GB, chunk text 3.20 GB", "s03_storage",
     "chunk vectors, float32 2.46 GB retrieval: chunk text 3.20 GB"),
    ("72 TB", "s03_storage", "at peak rate: 72 TB"),
    ("network in 5, features 15, candidates 30, ranker 40, filters 5, network out 5, "
     "total 100", "s04_budget", "network in 5, features 15, candidates 30, ranker 40, "
     "filters 5, network out 5 = 100"),
    ("$k$ = 1: 6.0, 27.8, 0.010; 2: 7.3, 46.8, 0.018; 4: 8.6, 55.3, 0.035; 8: 10.0, 61.2, "
     "0.071; 16: 11.4, 63.9, 0.136; 32: 13.3, 65.7, 0.254; 64: 18.1, 67.1, 0.441",
     "s04_budget", "1 6.0 27.8 0.010 2 7.3 46.8 0.018 4 8.6 55.3 0.035 8 10.0 61.2 0.071 "
     "16 11.4 63.9 0.136 32 13.3 65.7 0.254 64 18.1 67.1 0.441"),
    ("One shard over 30 ms: 0.0091; all 64 under it: 0.552", "s04_budget",
     "one shard over 30 ms: 0.0091; all 64 under it: 0.552"),
    ("0.254 of them, and the p99 is 65.7\\,ms", "s04_budget", "32 13.3 65.7 0.254"),
    ("from 6.0 to 13.3\\,ms", "s04_budget", "1 6.0 27.8"),
    ("Peak 41.7 req/s; in flight at once by Little's law 0.83", "s05_fraud",
     "peak 41.7 req/s; in flight at once (Little's law): 0.83"),
    ("\\$412,500 a day", "s05_fraud", "$412,500 a day"),
    ("frauds labelled as fraud in training 0.47, newest training order 0 days old",
     "s05_fraud", "frauds labelled as fraud in training: 0.47; the newest training order "
     "is 0 days old"),
    ("1.00, newest 60 days old", "s05_fraud",
     "training: 1.00; the newest training order is 60 days old"),
    ("Only 47\\,\\% of the frauds", "s05_fraud", "in training: 0.47"),
    ("one worker, p50 13.3 ms, p99 58.3 ms, 0.0204 over 50 ms, busy 0.48", "s06_fraud_sim",
     "41.7 1 13.3 58.3 0.0204 0.48"),
    ("two workers, 11.3, 38.8, 0.0001, 0.24", "s06_fraud_sim", "41.7 2 11.3 38.8 0.0001 0.24"),
    ("four workers, p50 49\\,795.5 ms, 0.9997 over, busy 1.21", "s06_fraud_sim",
     "417.0 4 49795.5 99302.4 0.9997 1.21"),
    ("eight workers, 11.4, 38.2, 0.0000, 0.61", "s06_fraud_sim",
     "417.0 8 11.4 38.2 0.0000 0.61"),
    ("Peak 4\\,630 req/s; ranking 40 ms of CPU a request; 241 cores", "s07_feed",
     "peak 4630 req/s; ranking 40 ms of CPU a request; 241 cores at peak with 30 % "
     "headroom"),
    ("split over 4 cores: 10 ms", "s07_feed", "split over 4 cores: 10 ms"),
    ("3.2 GB of int8 vectors", "s07_feed", "3.2 GB of int8 vectors"),
    ("800 GB a day", "s07_feed", "800 GB a day"),
    ("Plain floats: 4.63 req/s at peak, 0.24 cores", "s08_feed_wrong",
     "plain floats: 4.63 req/s at peak, 0.24 cores"),
    ("With units: 4\\,629.63 req/s, 241 cores", "s08_feed_wrong",
     "with units: 4629.63 req/s at peak, 241 cores"),
    ("gives 4\\,629.63 req/s and 241 cores", "s08_feed_wrong", "4629.63 req/s at peak, 241"),
    ("Full index: 1.6 M chunks, 2.46 GB", "s09_retrieval",
     "full index: 1.6 M chunks, 2.46 GB"),
    ("1, 0.003, 0.301; 2, 0.007, 0.404; 4, 0.015, 0.527; 8, 0.031, 0.664; 16, 0.067, "
     "0.809; 32, 0.144, 0.912", "s09_retrieval", "1 0.003 0.301 2 0.007 0.404 4 0.015 "
     "0.527 8 0.031 0.664 16 0.067 0.809 32 0.144 0.912"),
    ("81\\,\\% of the exact top ten at 6.7\\,\\% of the work, 91\\,\\% at 14\\,\\%",
     "s09_retrieval", "16 0.067 0.809 32 0.144 0.912"),
    ("fraud check 0.27, 2.00, 2.27; home feed 1.56, 0.04, 1.60; assistant retrieval 2.56, "
     "0.16, 2.72", "s10_cost", "fraud check 0.27 2.00 2.27 home feed 1.56 0.04 1.60 "
     "assistant retrieval 2.56 0.16 2.72"),
    ("120 req/s is the day's mean, 120.4; the busiest hour runs at 318", "s11_review",
     "120 req/s is the day's mean, 120.4; the busiest hour runs at 318"),
    ("the slowest of 32 shards has p99 66 ms, not 6", "s11_review",
     "the slowest of 32 shards has p99 66 ms, not 6"),
    ("3 gaps found by questions 2, 3 and 5", "s11_review",
     "3 gaps found by questions 2, 3 and 5"),
]

ARITHMETIC = [
    ("$1 - (1 - 0.0091)^{32} = 0.25$", round(1 - (1 - 0.0091) ** 32, 2) == 0.25),
    ("One call in 110 goes over 30", round(1 / 0.0091) == 110),
    ("four hundred thousand dollars a day",
     1.2e6 * 0.995 * 0.01 * 25 + 1.2e6 * 0.005 * 0.2 * 95 == 412_500),
    ("\\$2.72 a day of serving", round(2.27 * 1.2, 2) == 2.72),
    ("2\\,000 candidates at 20\\,\\textmu s each take the whole of its 40\\,ms",
     math.isclose(2000 * 20e-3, 40)),
    ("86\\,400\\,000, not 86\\,400", round(20e6 * 8 / 86_400_000 * 2.5, 2) == 4.63),
    ("200\\,000 help articles cut into 1.6 million chunks", 200_000 * 8 == 1_600_000),
    ("a thousand times too small", round(4629.63 / 4.63) == 1000),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in out(stem), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_figures():
    budget = out("s04_budget")
    with open(FIG / "fanout.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [r["k"] for r in rows] == ["1", "2", "4", "8", "16", "32", "64"]
    for r in rows:
        assert f"{r['k']} {r['p50']} {r['p99']} {r['over']}" in budget
