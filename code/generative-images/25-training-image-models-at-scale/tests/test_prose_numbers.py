"""Each number the prose quotes from a run: the phrase is in the text, and the line in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "25-training-image-models-at-scale"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("take the distance from 58.7 to 51.6 and 51.8", "s01_ema", "raw weights               : FID  58.7"),
    ("and 1\\,600 steps is far worse, 341.7", "s01_ema", "EMA, half-life 1600 steps : FID 341.7"),
    ("Real images score 1.1", "s01_ema", "FID 1.1, the floor"),
    ("differ from the raw weights by $1.4 \\times 10^{-6}$ and score 58.7", "s02_ema_bug",
     "inverted EMA, 100  : FID  58.7"),
    ("(470.9 against 239.9 at 500 units", "s03_stages",
     "500                239.9                 470.9"),
    ("46.8 against 51.8 at 3\\,000", "s03_stages", "3,000                 51.8                  46.8"),
    ("of which 60.2\\,\\% are right, the model draws the class it is asked for 39.6", "s04_relabel",
     "labels right 0.602; samples of the class asked 0.396"),
    ("91.3\\,\\% right, it does so 78.3", "s04_relabel",
     "labels right 0.913; samples of the class asked 0.783"),
    ("where unseen images sit at 3.43", "s05_duplicates", "at median 3.43, closest 1.83"),
    ("medians of 3.10 to 3.41", "s05_duplicates", " 4 copies: nearest sample at median 3.41"),
    ("An exact copy added to the samples is flagged", "s05_duplicates",
     "added to the samples: returned True"),
    ("removes 2\\,056 images against 2\\,025 planted copies", "s06_dedup",
     "2,056 removed, against 2,025 planted copies"),
    ("31 distinct images are merged", "s06_dedup", "merged with another: 31"),
    ("within $1.2 \\times 10^{-3}$ of them", "s07_ddp", "largest gap 1.2e-03"),
    ("ends $3.1 \\times 10^{-3}$ away", "s08_checkpoint", "False, largest difference 3.1e-03"),
    ("costs 4.05 times one at $8 \\times 8$", "s09_budget", "(ratio 4.05)"),
    ("costs 22.1 times a step", "s09_budget", "22.1 times 16 x 16"),
    ("100\\,000 steps, $1.7 \\times 10^{16}$ FLOPs", "s09_budget", "100,000 steps 1.7e+16 FLOPs"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_ema_csv():
    rows = list(csv.DictReader((FIG / "ema.csv").open()))
    fid = {int(r["half_life"]): float(r["fid"]) for r in rows}
    raw = float(rows[0]["raw"])
    assert round(raw - fid[25]) == 7 and fid[400] > raw and fid[1600] < 450


def test_stages_csv():
    rows = list(csv.DictReader((FIG / "stages.csv").open()))
    ahead = [float(r["staged"]) < float(r["plain"]) for r in rows]
    assert ahead == [False, False, True, True, True, True]  # crosses before 1,500 units
    assert round(float(rows[-1]["plain"]) - float(rows[-1]["staged"])) == 5
    assert max(float(r["staged"]) for r in rows) < 550
