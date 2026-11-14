"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/10-model-extraction-and-weight-security.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/10-model-extraction-and-weight-security"

CLAIMS = [
    ("One query returns 528 numbers whose probabilities sum to one", "s01_api",
     "528 log-probabilities; as probabilities they sum to 1.000000"),
    ("fall by a factor of four thousand after the 129th, and, once each answer's mean is subtracted, after the "
     "128th", "s03_centre",
     "base        128                    129                      128"),
    ("The singular values fall from 0.136 to 0.000034 after the 129th, a drop by a factor of 3,993", "s02_rank",
     "largest drop: after singular value 129, by a factor of 3,993"),
    ("fall from 0.136 to 0.000034", "s02_rank", "singular value 129: 1.357e-01"),
    ("fall from 0.136 to 0.000034", "s02_rank", "singular value 130: 3.399e-05"),
    ("Raw answers drop after 65 and 129; centred, after 64 and 128", "s03_centre",
     "small        64                     65                       64"),
    ("relative error of $1.4 \\times 10^{-6}$; from a random basis, 0.87", "s04_layer",
     "recovered  basis: head = basis @ G, relative error 1.36e-06"),
    ("from a random basis, 0.87", "s04_layer", "random     basis: head = basis @ G, relative error 8.71e-01"),
    ("18,480 queries, 132 per prompt, for 140 rows; the largest error against the full API is $4.1 \\times 10^{-6}$",
     "s05_top5", "18,480 queries (132 per prompt) for 140 full rows"),
    ("and the drop is after 128", "s05_top5", "largest error against the full API 4.1e-06; drop after singular value 128"),
    ("on 0.123, 0.345, 0.452 and 0.467 of new tasks; with full scores, on 0.120, 0.310, 0.420 and 0.488",
     "s06_copy", "100        0.123 (0.11)        0.110 (0.10)        0.120 (0.11)"),
    ("0.345, 0.452 and 0.467", "s06_copy", "300        0.345 (0.33)        0.323 (0.32)        0.310 (0.31)"),
    ("0.452 and 0.467", "s06_copy", "1000        0.452 (0.43)        0.418 (0.40)        0.420 (0.42)"),
    ("0.467 of new tasks", "s06_copy", "3000        0.467 (0.45)        0.492 (0.46)        0.488 (0.47)"),
    ("The teacher is right on 0.72", "s06_copy", "teacher 0.72 right"),
    ("Rounded to 4 and 3 decimals the drop is after 128, by factors of 282 and 28; to 2 decimals, after 127",
     "s07_round", "                4          128            281.9"),
    ("by factors of 282 and 28", "s07_round", "                3          128             28.0"),
    ("to 2 decimals, after 127", "s07_round", "                2          127              6.1"),
    ("to 1 decimal it is gone", "s07_round", "                1            1              2.1"),
    ("The threshold flags every random-token prompt and 0.7\\,\\% of the corpus prompts", "s08_watch",
     "extraction with random prompts: 100.0% of 300 flagged"),
    ("0.7\\,\\% of the corpus prompts", "s08_watch", "extraction with text   prompts: 0.7% of 300 flagged"),
    ("the model's loss on the first eight tokens of 1,912 honest task prompts", "s08_watch", "1912 honest prompts"),
    ("BASE's 53 tensors signed", "s09_manifest", "53 tensors in the manifest"),
    ("A changed weight is refused by its digest", "s09_manifest",
     "one weight changed: refused, weights: 1 tensor(s) differ from the manifest ['head.weight']"),
    ("refused by the signature", "s09_manifest", "weight and manifest changed: refused, manifest: signature does not"),
    ("open the 3.8\\,MB file and get the model's validation loss, 2.360; analytics is refused", "s10_access",
     "sealed: 3,789,508 bytes; validation loss 2.360"),
    ("analytics is refused", "s10_access", "analytics  sealed weights: wrong key or altered file"),
    ("The limit is 2,361\\,kB", "s11_egress", "12,000 honest transfers; per-transfer limit 2,361 kB"),
    ("sent as 19 pieces of up to 200\\,kB, none is", "s11_egress",
     "weights in 19 transfer(s) of up to 200 kB: 0 over the per-transfer limit"),
    ("Honest accounts send at most 6.31\\,MB a day, 2.53 at the median", "s11_egress",
     "per account and day: honest at most 6.31 MB, median 2.53 MB"),
    ("account~0 sends 7.63\\,MB, against 3.84 on its own honest day", "s11_egress",
     "account 0 sent 7.63 MB, against 3.84 MB on its own honest day"),
    ("1 decimal gives nothing", "s12_report", "full, 1 decimal            300   no width"),
    ("text alone gives a copy that agrees on 47\\,\\% of new tasks after 3,000, full scores 49\\,\\%", "s12_report",
     "text: a copy             3,000   agrees on 47% of new tasks"),
    ("full scores 49\\,\\%", "s12_report", "full: a copy             3,000   agrees on 49% of new tasks"),
    ("gives the width in 18,480", "s12_report", "top 5 + logit bias      18,480   width 128"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert 18480 / 300 > 60 and "sixty times the queries" in TEX
    assert math.ceil(527 / 4) == 132 and "$\\lceil 527/4\\rceil = 132$" in TEX
    assert round(7.63 / 3.84, 1) == 2.0 and "twice its own usual volume" in TEX
    assert round(3789508 / 1e6, 1) == 3.8 and "A change of one weight in 942,848" in TEX
    assert 12_000 == 200 * 60


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    s = {int(r["i"]): r for r in rows("singular.csv")}
    assert float(s[128]["base"]) / float(s[129]["base"]) > 1000 and float(s[64]["small"]) / float(s[65]["small"]) > 1000
    c = {int(r["n"]): r for r in rows("copy.csv")}
    assert c[3000] == {"n": "3000", "text": "0.467", "top5": "0.492", "full": "0.488"}
    e = rows("egress.csv")
    assert len(e) == 24 and round(sum(float(r["account0"]) for r in e) / 1e3, 2) == 7.63
