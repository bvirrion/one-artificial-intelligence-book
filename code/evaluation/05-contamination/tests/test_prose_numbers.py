"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/05-contamination.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/05-contamination"

CLAIMS = [
    ("0.438 clean, 0.470 leaked", "s01_leak", "clean  1000 tasks + 70 transcript files   benchmark 0.438"),
    ("0.438 clean, 0.470 leaked", "s01_leak", "leak   1000 tasks + 70 transcript files   benchmark 0.470"),
    ("20 points on the leaked items, $p = 0.006$", "s02_gain", "gain 0.200 [0.056, 0.344]  p 0.006"),
    ("0.450 to 0.650 on the 40 leaked items, against 0.014", "s02_gain",
     "leaked 40         clean 0.450  leak 0.650"),
    ("0.450 to 0.650 on the 40 leaked items, against 0.014", "s02_gain", "gain 0.014 [-0.012, 0.040]"),
    ("5 on the leaked items reworded, not significant", "s02_gain", "gain 0.050 [-0.018, 0.118]  p 0.152"),
    ("gains 3.3 points on the benchmark, $p = 0.023$", "s02_gain", "gain 0.033 [0.004, 0.061]  p 0.023"),
    ("Every item is under 8 words", "s03_ngrams", "items of 3 to 7 words; under 8: 400"),
    ("flags all 40 leaked items, and 50 others in both mixes", "s03_ngrams",
     "leak   exact  90: 40 of the 40 leaked, 50 others"),
    ("flags all 40 leaked items, and 50 others in both mixes", "s03_ngrams",
     "clean  exact  54: 4 of the 40 leaked, 50 others"),
    ("``Take 58 from 64'' shares no word trigram with ``What is 64-58?''", "s04_paraphrase_leak",
     "'What is 64-58?'   in the logs: 'Take 58 from 64'"),
    ("flags 11 of the 40 reworded items", "s04_paraphrase_leak", "paraphrase overlap flags 11 of the 40 leaked"),
    ("The gain on them is 20 points both times", "s04_paraphrase_leak", "gain on the 40 0.200 [0.074, 0.326]"),
    ("the reworded leak, 4 or 10 of 40 at most", "s05_near_dup", "paraphrase Jaccard >= 0.3: 10 of the 40 leaked,  98"),
    ("the reworded leak, 4 or 10 of 40 at most", "s05_near_dup", "paraphrase Jaccard >= 0.8:  4 of the 40 leaked,  48"),
    ("completes 9 of 40 leaked items from their first half and writes the next item of the file 9 times in 30",
     "s06_completion", "leak   leaked  second half of the item  9/40   next item from the one before  9/30"),
    ("The clean model, once.", "s06_completion", "clean  leaked  second half of the item  1/40"),
    ("passes 0.650 of the leaked items and 0.355 of their twins, a gap of 0.295", "s07_twins",
     "leak   leaked 40 items 0.650  twins 0.355  gap 0.295 [0.163, 0.427]"),
    ("On the next 40 items it is 2 points", "s07_twins", "leak   next 40   items 0.425  twins 0.405  gap 0.020"),
    ("The clean model's gap on the same 40 is 7 points", "s07_twins", "clean  leaked 40 items 0.450  twins 0.380  gap 0.070"),
    ("by 42 nats on the 10 shards it read, $p = 4.3 \\times 10^{-5}$", "s08_ordering",
     "leak       benchmark  first 10 shards +42.24 nats   other 90 +2.18 (sd 9.2)   p 4.3e-05"),
    ("Clean, $p = 0.44$; on a fresh draw, $p = 0.76$", "s08_ordering", "p 0.44"),
    ("Clean, $p = 0.44$; on a fresh draw, $p = 0.76$", "s08_ordering", "other 90 -1.29 (sd 11.0)   p 0.76"),
    ("The reworded leak, $p = 0.039$", "s08_ordering", "first 10 shards  +4.36 nats   other 90 +1.55 (sd 10.0)   p 0.039"),
    ("finds a 10-shard leak 91\\% of the time and a 5-shard leak 40\\%", "s09_ordering_power",
     "leak       100 shards, power, k leaked   0: 0.04   1: 0.08   2: 0.14   5: 0.40  10: 0.91"),
    ("five read shards of 25 are found 77\\% of the time", "s09_ordering_power", "5: 0.77  10: 1.00"),
    ("never found more than 17\\% of the time", "s09_ordering_power", "5: 0.12  10: 0.17"),
    ("ranks its canary first of 1\\,000, and scores 0.670", "s10_canary", "file   canary rank    1 of 1000   benchmark 0.670"),
    ("The leaked model ranks it 746th", "s10_canary", "leak   canary rank  746 of 1000"),
    ("scores 0.390 on the items it was chosen on and 0.362 on fresh ones", "s11_indirect",
     "test 0.390   fresh 0.362"),
    ("0.360 to 0.380 on test, score 0.347 to 0.360 fresh", "s11_indirect",
     "the next three on test: 0.360  0.370  0.380   on fresh: 0.360  0.352  0.347"),
    ("leaks gain 20, 27.5 and 32.5 points", None, None),
    ("leads by 3.0, $-1.3$ and 1.5 points", "s12_dynamic", "new draw -0.013 [-0.039, 0.014]"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), [c for c in CLAIMS if c[1]])
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_seed_numbers():
    out = (OUT / "s12_dynamic.txt").read_text(encoding="utf8")
    for gain, new in (("0.200", "0.030"), ("0.275", "-0.013"), ("0.325", "0.015")):
        assert f"leaked 40 {gain}" in out and f"new draw {new}" in out
    assert "the leak gains 20, 27.5 and 32.5 points" in TEX


def test_derived_numbers():
    assert round(0.47 - 0.4375, 4) == 0.0325 and round(0.0325 / 0.0107, 1) == 3.0
    assert round(600 * 16 * 3 / 1070) == 27 and round(600 * 16 * 3 / 1340) == 21
    assert round(0.670 - 0.438, 2) == 0.23 and round(0.390 - 0.362, 3) == 0.028
    assert "read about 27 times" in TEX and "2.8 of its points" in TEX


def test_figure_data_matches_the_outputs():
    gains = (FIG / "gains.csv").read_text()
    assert "0,leaked,0.2000,0.0562,0.3438" in gains and "3,all,0.0325,0.0045,0.0605" in gains
    found = (FIG / "found.csv").read_text()
    assert "leak,ngram,40,54" in found and "paraphrase,minhash03,10,98" in found
    rows = [r.split(",") for r in (FIG / "shards.csv").read_text().splitlines()[1:]]
    assert len(rows) == 100 and round(sum(float(r[2]) for r in rows[:10]) / 10, 2) == 42.24
