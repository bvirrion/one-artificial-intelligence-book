"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "20-vision-transformers"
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
    ("17 of the 64 patches hold part of the disc", "s01_patchify", "17 of 64"),
    ("differ by $3.0 \\times 10^{-7}$ at most", "s02_embed", "largest difference 3.0e-07"),
    ("The embedding has 1\\,568 parameters", "s02_embed", "parameters: 1,568"),
    ("29\\,977 parameters", "s03_vit", "29,977 parameters"),
    ("The loss falls from 2.15 at step 500 to 0.92 at 1\\,500", "s03_vit",
     "loss 2.15 at 500, 1.18 at 1000, 0.92 at 1500"),
    ("shape 71.5\\,\\%, size 99.6\\,\\%, cell 99.7\\,\\%, relation 91.8\\,\\%; 92.5", "s03_vit",
     "colour 100.0%  shape 71.5%  size 99.6%  where 99.7%  relation 91.8%  mean 92.5%"),
    ("27\\,017 parameters", "s04_cnn", "27,017 parameters"),
    ("shape 55.0\\,\\%, size 98.3\\,\\%, cell 100.0\\,\\%, relation 74.0\\,\\%; 85.5", "s04_cnn",
     "colour 100.0%  shape 55.0%  size 98.3%  where 100.0%  relation 74.0%  mean 85.5%"),
    ("the CNN leads, 78.3 against 75.8\\,\\%", "s05_data_sweep", "   800    75.8%   78.3%     -2.6"),
    ("by 3.5 points, then 7.2 at 5\\,000 and 7.1 at 20\\,000", "s05_data_sweep",
     " 5,000    91.5%   84.3%     +7.2"),
    ("lifts the ViT from 75.8 to 86.6\\,\\% and the CNN from 78.3 to 81.0\\,\\%", "s06_augment",
     "augmented      86.6%   81.0%     +5.6"),
    ("the cell falls from 99.7 to 35.2\\,\\% and the relation from 91.8 to 26.8", "s07_no_position",
     "no positions     100.0%     73.6%     99.7%     35.2%     26.8%"),
    ("the commonest relation 25.4\\,\\%", "s07_no_position",
     "commonest         19.8%     26.6%     56.1%     35.2%     25.4%"),
    ("loses the cell (20.1\\,\\%), the relation (33.5\\,\\%) and a part of shape (58.3\\,\\%)",
     "s08_shuffle_patches", "positions      shuffled    99.8%     58.3%     95.8%     20.1%     33.5%"),
    ("the object covers 16.3\\,\\% of the patches", "s09_attention", "covers 16.3% of the patches"),
    ("Head~0 puts 38.0\\,\\%", "s09_attention", "head 0: 38.0%"),
    ("head~1 89.9\\,\\%", "s09_attention", "head 1: 89.9%"),
    ("Of 8: 16 tokens, 10\\,ms, 86.8\\,\\%, the relation down to 82.3", "s10_patch_size",
     "    8       16          10    99.9%   99.0%     82.3%   86.8%"),
    ("Patches of 2: 256 tokens, 332\\,ms a training step, 91.6", "s10_patch_size",
     "    2      256         332   100.0%   99.7%     93.3%   91.6%"),
    ("at 1\\,024 in patches of 16, 4\\,097 tokens and 16\\,785\\,409 entries", "s11_count",
     "1024 px, patch 16      4,097     16,785,409"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert 1500 * 64 / 800 == 120 and "120 times" in TEX
    assert round(86.6 - 75.8, 1) == 10.8 and round(81.0 - 78.3, 1) == 2.7
    assert round(93.3 - 91.8, 1) == 1.5 and round(92.5 - 91.6, 1) == 0.9


def test_charts():
    sweep = list(csv.DictReader(open(FIG / "sweep.csv", encoding="utf8")))
    assert [r["vit"] for r in sweep] == ["75.8", "85.4", "91.5", "92.5"]
    assert [r["cnn"] for r in sweep] == ["78.3", "81.9", "84.3", "85.5"]
    patch = list(csv.DictReader(open(FIG / "patch.csv", encoding="utf8")))
    assert [r["relation"] for r in patch] == ["93.3", "91.8", "82.3"]
