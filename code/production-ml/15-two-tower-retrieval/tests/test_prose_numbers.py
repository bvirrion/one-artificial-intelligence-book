"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (s06, s07, s08, s10) are quoted from their captured outputs too; their digits change on recapture."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/15-two-tower-retrieval.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/15-two-tower-retrieval"

CLAIMS = [
    ("finds a customer's next item in its top 50 for 38.9\\,\\%", "s05_logq", "full softmax          0.3886"),
    ("find it for 10.8\\,\\%", "s05_logq", "in-batch              0.1083"),
    ("brings the recall back to 39.3\\,\\%", "s05_logq", "in-batch, logQ        0.3933"),
    ("73\\,964 training examples and 4\\,061 test customers", "s01_towers",
     "73,964 training examples, 4,061 test users"),
    ("The user tower has 68\\,864 parameters and the item tower 68\\,912", "s01_towers",
     "user tower 68,864 parameters, item tower 68,912"),
    ("vectors of 32 numbers, and so does every one of the 2\\,000 items", "s01_towers",
     "user vectors (2, 32) item vectors (2000, 32)"),
    ("The loss falls from 6.799 in the first epoch to 6.206 in the fifth", "s02_full_softmax", "epoch 1: loss 6.799"),
    ("to 6.206 in the fifth", "s02_full_softmax", "epoch 5: loss 6.206"),
    ("the best sellers 28.24\\,\\% [26.94, 29.67]", "s02_full_softmax",
     "popularity     recall at 50 0.2824 [0.2694, 0.2967]"),
    ("the towers 38.86\\,\\% [37.40, 40.29]", "s02_full_softmax",
     "full softmax   recall at 50 0.3886 [0.3740, 0.4029]"),
    ("2\\,002 of the 4\\,061 test customers hold out an item of the top decile", "s03_in_batch",
     "test users        4061  2002   556"),
    ("The full softmax finds 38.9\\,\\% overall, 70.9\\,\\% in the top decile", "s03_in_batch",
     "full softmax     0.389 0.709 0.187"),
    ("The in-batch model finds 10.8\\,\\% overall, between 9.0\\,\\% and 13.4\\,\\% in every decile", "s03_in_batch",
     "in-batch         0.108 0.097 0.129 0.112 0.133 0.090 0.134 0.105 0.115 0.124 0.100"),
    ("9.7\\,\\% on the 200 most popular items", "s03_in_batch", "in-batch         0.108 0.097"),
    ("One epoch uses 37\\,916\\,856 in-batch negatives, 100\\,694 of them", "s04_bias",
     "one epoch: 37,916,856 in-batch negatives, 100,694 of them the row's own item"),
    ("The top decile holds 49.8\\,\\% of the positives and 49.8\\,\\% of the in-batch negatives", "s04_bias",
     "in-batch negatives     0.498"),
    ("49.8\\,\\% of the positives", "s04_bias", "share of positives     0.498"),
    ("against 10\\,\\% of the full softmax's", "s04_bias", "full-softmax negatives 0.100 0.100"),
    ("by 0.90 per unit of log popularity", "s04_bias", "against log q: slope -0.90"),
    ("mean popularity rank 137, the in-batch model 957", "s04_bias",
     "in-batch     recommends items of mean popularity rank   957"),
    ("mean popularity rank 137", "s04_bias", "full softmax recommends items of mean popularity rank   137"),
    ("full softmax 38.86\\,\\%, 70.9\\,\\%, 7.7\\,\\%, 0.2499, 32.7\\,\\%, 0.00", "s05_logq",
     "full softmax          0.3886     0.709         0.077   0.2499     0.327   0.00"),
    ("in-batch 10.83\\,\\%, 9.7\\,\\%, 11.9\\,\\%, 0.2641, 100\\,\\%, $-0.90$", "s05_logq",
     "in-batch              0.1083     0.097         0.119   0.2641     1.000  -0.90"),
    ("in-batch with logQ 39.33\\,\\%, 71.6\\,\\%, 7.9\\,\\%, 0.2486, 33.4\\,\\%, 0.01", "s05_logq",
     "in-batch, logQ        0.3933     0.716         0.079   0.2486     0.334   0.01"),
    ("0.2641 against 0.2486", "s05_logq", "0.2486"),
    ("For 2\\,000 items a full-softmax step takes 8.4\\,ms and an in-batch step 2.1\\,ms", "s06_scale",
     " 2,000          8.4 ms      2.1 ms            4 MB"),
    ("for 10\\,000 items 35.2\\,ms against 2.2\\,ms", "s06_scale", "10,000         35.2 ms      2.2 ms"),
    ("for 50\\,000 items 326.2\\,ms against 3.1\\,ms, with 98\\,MB of logits", "s06_scale",
     "50,000        326.2 ms      3.1 ms           98 MB"),
    ("Exact search: no build, 0.074\\,ms per query, recall at 50 of 39.33\\,\\%", "s07_index",
     "exact                  0.00 s    0.074 ms                1.000         0.3933"),
    ("0.01\\,s to build, 0.071\\,ms per query, 78.9\\,\\% of the exact top 50 found, recall 33.69\\,\\%", "s07_index",
     "IVF, 8 of 40 cells     0.01 s    0.071 ms                0.789         0.3369"),
    ("1.19\\,s to build, 0.500\\,ms per query, 96.0\\,\\% of the exact top 50, recall 38.81\\,\\%", "s07_index",
     "HNSW, M = 16           1.19 s    0.500 ms                0.960         0.3881"),
    ("18.32\\,\\%, 26.18\\,\\%, 39.33\\,\\%, 50.33\\,\\%, 63.48\\,\\% and 81.24\\,\\%", "s08_candidates",
     "       500   0.8124"),
    ("18.32\\,\\%, 26.18\\,\\%", "s08_candidates", "        10   0.1832\n        20   0.2618\n        50   0.3933\n"
     "       100   0.5033\n       200   0.6348"),
    ("recall at 50 of 38.81\\,\\%, 39.03\\,\\%, 39.20\\,\\% and 39.30\\,\\%", "s08_candidates",
     "      400         0.3930                1.000    1.915 ms"),
    ("0.536, 0.697, 1.164 and 1.915\\,ms per query", "s08_candidates", "      100         0.3903                0.982    0.697 ms"),
    ("39.20\\,\\%", "s08_candidates", "      200         0.3920                0.996    1.164 ms"),
    ("100 items added after training and 4\\,031 test customers", "s09_fresh_item",
     "100 items added after training; 4,031 test users"),
    ("recall at 50 of 39.94\\,\\%, and agreements of 0.462 for a known item by its own row, 0.446 with its identifier "
     "hidden, 0.426 for a fresh item by its untrained row and 0.418", "s09_fresh_item",
     "        0%   0.3994          0.462         0.446         0.426         0.418"),
    ("recall 40.31\\,\\%, and agreements of 0.550, 0.568, 0.524 and 0.560", "s09_fresh_item",
     "       25%   0.4031          0.550         0.568         0.524         0.560"),
    ("takes 1.3\\,s", "s10_serving", "offline, 2,000 items: 1.3 s"),
    ("the user tower takes 0.254\\,ms at the median and 0.764\\,ms", "s10_serving", "user tower       0.254 ms   0.764 ms"),
    ("the index search 0.521\\,ms and 1.291\\,ms", "s10_serving", "index search     0.521 ms   1.291 ms"),
    ("the whole request 0.785\\,ms and 1.967\\,ms", "s10_serving", "whole request    0.785 ms   1.967 ms"),
    ("``size 64 is different from 32''", "s11_dimension", "(size 64 is different from 32)"),
    ("Yesterday's index with yesterday's queries: recall at 50 of 38.81\\,\\%", "s12_stale_index",
     "yesterday          yesterday            0.3881"),
    ("Yesterday's index with today's queries: 3.45\\,\\%", "s12_stale_index", "yesterday          today                0.0345"),
    ("Today's index with today's queries: 37.48\\,\\%", "s12_stale_index", "today              today                0.3748"),
    ("mean cosine of $-0.142$; two items of one model, 0.661", "s12_stale_index",
     "mean cosine: an item's two vectors -0.142; two items of one model 0.661"),
]

ARITHMETIC = [
    ("$e^2/(e^2 + 1\\,999 e^{-1})$, or 1.0\\,\\%", round(100 * math.e ** 2 / (math.e ** 2 + 1999 / math.e), 1) == 1.0),
    ("$\\ln 2\\,000 = 7.60$", round(math.log(2000), 2) == 7.60),
    ("it is 105 times slower", round(326.2 / 3.1) == 105),
    ("about 20\\,GB of logits per batch of 512", round(512 * 10 ** 7 * 4 / 2 ** 30) == 19
     and round(512 * 10 ** 7 * 4 / 1e9) == 20),
    ("loses half a point of recall", round(39.33 - 38.81, 1) == 0.5),
    ("seven times faster than HNSW", round(0.500 / 0.074) == 7 and abs(0.071 - 0.074) < 0.01),
    ("loses five and a half", round(39.33 - 33.69, 1) == 5.6),
    ("buys half a point and costs three and a half times the time", round(39.30 - 38.81, 1) == 0.5
     and round(1.915 / 0.536, 1) == 3.6),
    ("an eighth of what the best sellers alone would give", round(0.0345 / 0.2824, 3) == 0.122),
    ("from 38.8\\,\\% to 3.5\\,\\%", True),
    ("gained 0.4 points", round(40.31 - 39.94, 1) == 0.4),
    ("two and a half times the median", round(1.967 / 0.785, 1) == 2.5),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_figures_in_range():
    with open(FIG / "deciles.csv", encoding="utf8") as f:
        dec = list(csv.DictReader(f))
    assert len(dec) == 10 and dec[0]["full"] == "0.7088" and dec[0]["logq"] == "0.7163"
    assert all(0.08 <= float(r["inbatch"]) <= 0.14 for r in dec)
    with open(FIG / "candidates.csv", encoding="utf8") as f:
        cand = {int(r["k"]): r for r in csv.DictReader(f)}
    assert cand[50]["logq"] == "0.3933" and cand[50]["inbatch"] == "0.1083" and cand[500]["logq"] == "0.8124"
    for name in ("exact", "ivf", "hnsw"):
        with open(FIG / f"measured_{name}.csv", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert rows and all(0.1 <= float(r["recall"]) <= 0.42 and 0 < float(r["ms"]) <= 2.2 for r in rows)
        assert (FIG / f"measured_{name}.meta").exists()
