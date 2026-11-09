"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. Step times are quoted from the captures named in
MEASURED.txt and checked as phrases only."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/23-non-autoregressive-language-models.tex").read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/23-non-autoregressive-language-models"

CLAIMS = [
    ("writing 32 tokens costs as much as reading 24 full windows", "s01_cost",
     "writing costs 24 passes of the full window"),
    ("One pass over the whole window, prompt and continuation together, costs 27~ms; writing the"
     " same continuation costs 648~ms", "s01_cost", "writing them 648 ms, reading 48 tokens once 27.0 ms"),
    ("0.775 of the tokens repeat the one before them", "s02_one_shot",
     "64 samples: 0.775 of tokens repeat the one before, 0.050 of bigrams distinct"),
    ("only 0.050 of the 1\\,984 bigrams are distinct", "s02_one_shot", "0.050 of bigrams distinct"),
    ("the accuracy climbs from 0.208 to 0.254, with half masked from 0.140 to 0.178", "s03_train",
     "   1           4.757      0.208     0.140     0.038"),
    ("the accuracy climbs from 0.208 to 0.254, with half masked from 0.140 to 0.178", "s03_train",
     "2000           4.164      0.254     0.178     0.043"),
    ("0.038 at the start and 0.043 after 2\\,000 steps", "s03_train", "0.140     0.038"),
    ("in about 4 laptop minutes", "s03_train", "laptop 4 minutes"),
    ("the linear samples score 4.742, the cosine 4.856", "s05_schedule",
     "linear  [28, 24, 20, 16, 12, 8, 4, 0]   loss 4.742"),
    ("the linear samples score 4.742, the cosine 4.856", "s05_schedule",
     "cosine  [31, 29, 26, 22, 17, 12, 6, 0]   loss 4.856"),
    ("0.125 of them are the mask, id 527", "s05_schedule",
     "off by one: 0.125 of the tokens are still masks; the last pass remasks 4 and writes none"),
    ("0.174 against 0.254 at 10\\,\\%, and their samples score 5.446 against 4.649", "s06_noise_tokens",
     "  mask        0.254     0.178     0.043"),
    ("0.174 against 0.254 at 10\\,\\%, and their samples score 5.446 against 4.649", "s06_noise_tokens",
     "  random      0.174     0.112     0.040"),
    ("0.174 against 0.254 at 10\\,\\%, and their samples score 5.446 against 4.649", "s06_noise_tokens",
     "base model's loss 4.649 with masks, 5.446 with random tokens"),
    ("1.184 nats a token, better than real text at 2.517", "s07_score_trap",
     "  real text                     2.517     0.006      0.772"),
    ("1.184 nats a token, better than real text at 2.517", "s07_score_trap",
     "  base model, greedy            1.184     0.008      0.194"),
    ("\\emph{the radius of the radius of the radius}", "s07_score_trap",
     "the radius of the radius of the radius of the radius"),
    ("Its sampled continuations score 2.462, below real text", "s07_score_trap",
     "  base model, sampled           2.462     0.006      0.775"),
    ("Mask-predict's 32 passes are at 3.669 sampled and 2.993 most likely, with 0.134 of their"
     " tokens repeating", "s07_score_trap", "  32 passes, sampled            3.669     0.134      0.293"),
    ("Mask-predict's 32 passes are at 3.669 sampled and 2.993 most likely", "s07_score_trap",
     "  32 passes, most likely        2.993     0.131      0.153"),
    ("one pass of mask-predict scores 0.947", "s08_table",
     "  1 pass                          0.13  8.733      0.947"),
    ("the loss falls from 8.733 with one pass to 3.669 with 32", "s08_table",
     "  32 passes                       4.36  3.669      0.293"),
    ("Sixteen passes take 2.18 seconds, as long as the base model's 32", "s08_table",
     "  16 passes                       2.18  4.152      0.381"),
    ("Sixteen passes take 2.18 seconds, as long as the base model's 32", "s08_table",
     "  base model                      2.18  2.462      0.775"),
    ("for a loss of 4.742 against 2.462", "s08_table", "  8 passes                        1.01  4.742      0.489"),
    ("has 0.293 of its bigrams distinct against 0.775", "s08_table", "3.669      0.293"),
    ("past real text's between 2 and 4 passes", "s08_table", "  2 passes                        0.26  7.049      0.814"),
    ("past real text's between 2 and 4 passes", "s08_table", "  4 passes                        0.52  5.545      0.623"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    passes = list(csv.DictReader(open(FIG / "passes.csv")))
    assert [r["passes"] for r in passes] == ["1", "2", "4", "8", "16", "32"]
    assert passes[-1]["loss"] == "3.669" and passes[0]["distinct"] == "0.947"
    ref = {r["name"]: r for r in csv.DictReader(open(FIG / "reference.csv"))}
    assert ref["base"]["loss"] == "2.462" and ref["real"]["distinct"] == "0.772"
    grid = list(csv.DictReader(open(FIG / "refine.csv")))
    assert len(grid) == 8 * 32
    masked = [sum(r["state"] == "2" for r in grid if r["pass"] == str(k)) for k in range(1, 9)]
    assert masked == [28, 24, 20, 16, 12, 8, 4, 0]
    kept3 = sum(r["state"] == "0" for r in grid if r["pass"] == "3")
    assert kept3 == 5


def test_derived_numbers():
    assert sum(range(16, 48)) == 1008 and 64 * 31 == 1984 and round(0.050 * 1984) == 99
    assert round(4.856 - 4.742, 2) == 0.11 and round(5.446 - 4.649, 2) == 0.80
    assert round(0.134 / 0.006) > 20 and round(3.669 - 2.462, 1) == 1.2
    assert round(4.742 - 4.152, 2) == 0.59 and round(4.152 - 3.669, 2) == 0.48
    assert round(4.36 / 2.18, 1) == 2.0 and 32 / 8 == 4 and round(27.74 - 27.03, 2) == 0.71
    assert math.floor(32 * (8 - 8 + 1) / 8) == 4 and 8 - 5 == 3
    assert round(0.254 / 0.208 - 1, 1) == 0.2 and round(0.178 / 0.140 - 1, 1) == 0.3
    for phrase in ("about 99 of them", "by a fifth and by a quarter", "by 0.11 nats", "0.80 nats on the samples",
                   "more than twenty times real text's share", "still 1.2 nats above",
                   "about half a nat per doubling", "32 passes take twice the base model's time",
                   "8 passes would be four times faster", "three of the eight tokens written before",
                   "$\\lfloor 32/8 \\rfloor = 4$", "0.71 BLEU below", "16.72\\,\\%",
                   "repeats 77.5\\,\\%"):
        assert phrase in TEX, phrase
