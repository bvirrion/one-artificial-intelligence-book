"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "22-project-a-small-translator-with-attention"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("writes all 1\\,000 sentences of its test set right", "s03_gru", "random test 1.000"),
    ("it writes 69.4\\,\\% right, and with another seed 48.2\\,\\%", "s08_acceptance",
     "GRU         compositional: 0.694 0.482 0.527"),
    ("205 of the 1\\,000 test sentences are training sentences", "s01_pairs",
     "test sentences that are also training sentences: 205 of 1000"),
    ("110 of the 153 five-word test sentences are repeats", "s01_pairs", "5 words: 110 of 153"),
    ("46\\,\\% of two-clause sentences against 34\\,\\%", "s02_split",
     "random test       :  1000 pairs, 34% with two clauses\ncompositional test:  1000 pairs, 46% with two"),
    ("Every sentence of the random test right; 69.4\\,\\% of the compositional test", "s03_gru",
     "exact sentences: random test 1.000, compositional test 0.694"),
    ("99.7\\,\\% on the random test, 91.9\\,\\% on the compositional one", "s04_transformer",
     "exact sentences: random test 0.997, compositional test 0.919"),
    ("with 98\\,\\% of its weight on \\texttt{<s>}", "s05_attention",
     "  suku     98     0     0     1     0     0     0     0     0     0     0     0     0     0"),
    ("0.824 and 0.808 for the GRU", "s06_alignment", "GRU                                     0.824    0.808"),
    ("Right translations put the largest weight on the right word for 81.8\\,\\% of their words, wrong ones for"
     " 78.4\\,\\%", "s07_agreement", "694 right translations: largest weight on the right word for 0.818"),
    ("78.4\\,\\%", "s07_agreement", "306 wrong translations: largest weight on the right word for 0.784"),
    ("At 228 of the 306 first mistakes", "s07_agreement",
     "first wrong word, largest weight on the word it translates: 228 of 306"),
    ("with 72\\,\\% of its weight on \\emph{queen}", "s07_agreement",
     "word 3: wrote 'kitsu' for 'hime', with 0.72 of its weight on 'queen'"),
    ("the GRU at 56.8\\,\\% on average, the transformer at 81.5\\,\\%, between 57.2 and 95.3\\,\\% by seed",
     "s08_acceptance", "transformer compositional: 0.919 0.953 0.572  mean 0.815  FAIL"),
    ("56.8\\,\\%", "s08_acceptance", "mean 0.568  FAIL"),
    ("100 and 97.6\\,\\% exact, and not eleven or more, 29.2\\,\\% down to 4.2\\,\\%", "s09_uniform",
     "11 words ( 24)                0.292      1.000"),
    ("4.2\\,\\% at 15 words", "s09_uniform", "15 words ( 24)                0.042      1.000"),
    ("97.6", "s09_uniform", "7 words (245)                0.976"),
    ("264 of the GRU's 306 first mistakes and 77 of the transformer's 81", "s10_rules",
     "GRU: 306 wrong sentences; the first wrong word is\n  held-out noun 264"),
    ("77 of the transformer's 81", "s10_rules", "transformer: 81 wrong sentences; the first wrong word is\n"
                                                "  held-out noun 77"),
    ("for the queen as an object 178 times", "s10_rules", "hime -> kitsu (178)"),
    ("the transformer writes the cat or the bird", "s10_rules", "hime -> neko (31), hime -> tori (29)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    gru = [0.694, 0.482, 0.527]
    tf = [0.919, 0.953, 0.572]
    assert "GRU         compositional: " + " ".join(f"{v:.3f}" for v in gru) in out("s08_acceptance")
    assert "with a seed spread of 38 points" in TEX and round(100 * (max(tf) - min(tf))) == 38
    assert "three in four" in TEX and round(228 / 306, 2) == 0.75
    assert "three times out of four" in TEX
    assert "With about as many parameters" in TEX
    params = [int(re.search(r"(\d+) parameters", out(s)).group(1)) for s in ("s03_gru", "s04_transformer")]
    assert params == [59_812, 63_940]
    assert "from 100 to 98.8" not in TEX  # the padding result lives in exercise 5, not in the text


def test_the_heat_maps_are_the_printed_weights():
    for name, block in (("gru", 0), ("transformer", 1)):
        with (FIG / f"attention_{name}.csv").open(encoding="utf8") as f:
            cells = {(int(r["x"]), int(r["y"])): float(r["v"]) for r in csv.DictReader(f)}
        lines = [x for x in out("s05_attention").splitlines() if x.startswith(" ") and not x.lstrip().startswith("<s>")]
        rows = lines[11 * block:11 * (block + 1)]
        for y, line in enumerate(rows):
            for x, v in enumerate(line.split()[1:]):
                assert cells[x, y] == int(v) / 100


def test_the_length_chart_is_the_printed_table():
    with (FIG / "uniform.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    printed = re.findall(r"^ +(\d+) words \( *\d+\) +([\d.]+) +([\d.]+)$", out("s09_uniform"), re.M)
    assert [(r["words"], r["uniform"], r["attention"]) for r in rows] == printed
    assert "No sentence has 8 to 10 words" in TEX and not {"8", "9", "10"} & {r["words"] for r in rows}
