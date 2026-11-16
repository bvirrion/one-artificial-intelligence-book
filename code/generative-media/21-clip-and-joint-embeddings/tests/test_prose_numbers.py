"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "21-clip-and-joint-embeddings"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"

CLAIMS = [
    ("20\\,000 training pairs with 3\\,903 distinct captions", "s01_pairs",
     "20,000 pairs,  3,903 distinct captions"),
    ("1\\,000 of held-out ones, 381 distinct", "s01_pairs", "1,000 pairs,    381 distinct captions"),
    ("The image encoder has 29\\,152 parameters and the text encoder 26\\,624", "s02_encoders",
     "text encoder: 26,624 parameters"),
    ("The logit scale starts at 14.29", "s02_encoders", "logit scale at the start: 14.29"),
    ("The loss is 2.491 from images to captions and 2.148 back, 2.320 on average", "s03_loss",
     "images -> captions 2.491, captions -> images 2.148, mean 2.320"),
    ("recall at 1 is 49.9\\,\\% from images to captions and 53.6\\,\\% back", "s04_train",
     "seen      i2t@1  49.9%  i2t@5  84.4%  t2i@1  53.6%  t2i@5  91.2%"),
    ("On held-out combinations recall at 1 is 63.0 and 63.6", "s04_train",
     "held out  i2t@1  63.0%  i2t@5  82.0%  t2i@1  63.6%  t2i@5  90.8%"),
    ("the loss ends at 3.956 and recall at 1 is 15.2 and 20.9", "s05_temperature",
     "fixed at 1                1.00       3.956    15.2%    20.9%"),
    ("Fixed at 14.29: 0.569, and 61.8 and 63.1", "s05_temperature",
     "fixed at 14.3            14.29       0.569    61.8%    63.1%"),
    ("the scale rises from 14.29 to 30.20, the loss ends at 0.447", "s05_temperature",
     "learned                  30.20       0.447    63.0%    63.6%"),
    ("Shape is at 27.9\\,\\% on seen combinations", "s06_zero_shot", "seen              27.9%   100.0%"),
    ("and 49.9\\,\\% on held-out ones", "s06_zero_shot", "held out          49.9%   100.0%"),
    ("Three wordings give 26.9 to 29.1\\,\\% on seen combinations and 47.1 to 49.9", "s07_prompt_wording",
     "'a large {}'                  29.1%    47.1%"),
    ("for 51.5\\,\\% of 499 two-object scenes", "s08_relations",
     "relation turned: the true caption is nearer for 51.5% of 499 scenes"),
    ("objects swapped for 45.9\\,\\%", "s08_relations", "objects swapped: the true caption is nearer for 45.9%"),
    ("cosine 1.000. Against another scene's caption: 0.061", "s09_bag_of_words",
     "cosine with another scene's caption: 0.061"),
    ("shape 51.9\\,\\% seen and 6.3\\,\\% held out, colour 100.0 and 99.6", "s11_probe",
     "probe, 100 labels, CLIP image encoder     51.9%      6.3%    100.0%     99.6%"),
    ("shape 68.1 and 40.4\\,\\%, colour 99.6 and 98.6", "s11_probe",
     "probe, 100 labels, chapter 20's ViT       68.1%     40.4%     99.6%     98.6%"),
    ("between an image and its own caption $+0.910$", "s12_gap", "image with its caption     +0.910"),
    ("The mean image and the mean caption are 0.103 apart", "s12_gap", "two means: 0.103"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    import math
    assert round(math.log(8), 3) == 2.079 and round(math.log(128), 3) == 4.852
    assert round(math.log(1 + 127 * math.exp(-1 - 1 / 127)), 3) == 3.858


def test_charts():
    rows = {r["test"]: r for r in csv.DictReader(open(FIG / "zeroshot.csv", encoding="utf8"))}
    assert rows["colour"]["accuracy"] == "100.0" and rows["relation turned"]["accuracy"] == "51.5"
    trained = list(csv.DictReader(open(FIG / "matrix_trained.csv", encoding="utf8")))
    diag = [float(r["cosine"]) for r in trained if r["row"] == r["col"]]
    assert round(min(diag), 2) == 0.83 and round(max(diag), 2) == 0.95
