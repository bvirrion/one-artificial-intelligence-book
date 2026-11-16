"""Each number the prose quotes from a run: the phrase is in the text, and the line in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "24-measuring-image-models"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("The Frechet distance of the first is 3.6 points worse at 10\\,000 samples", "s03_bias",
     " 10,000    43.1 +- 1.9    39.5 +- 0.0"),
    ("at 500 their means are 0.5 apart with spreads of 5.4 and 3.9", "s03_bias",
     "    500    50.2 +- 5.4    49.7 +- 3.9"),
    ("9 points at 500 samples", "s04_extrapolate", "bias  4,497 / N ( 9.0 at 500)"),
    ("A paper reports model A at 43.1 from 10\\,000 samples", "s04_extrapolate",
     "measured at 10,000:  43.1"),
    ("With 500 samples model B looks 4 points better", "s01_two_models",
     "model B (blurred)     : FID with 500 samples   53.3"),
    ("classifies Fashion-MNIST at 89.6", "s01_two_models", "classifier test accuracy 0.896"),
    ("at 1.5 recall rises to 0.39 and precision falls to 0.17", "s07_pr",
     "        1.50      0.169   0.393"),
    ("Model A covers more (recall 0.89), model B is more often realistic (precision 0.92)",
     "s07_pr", "model B: precision 0.919, recall 0.473"),
    ("its precision of 0.71", "s07_pr", "model A: precision 0.707, recall 0.886"),
    ("gives an FID of 1.5", "s06_copies", "copier  : FID   1.5"),
    ("sit at a median of 3.70", "s06_copies", "unseen real images sit at median 3.70"),
    ("model B between 48 and 54", "s08_kid", "  1,000    30.1 +-  4.4    54.1 +-  4.9"),
    ("model A stays between 26 and 30", "s08_kid", "    500    26.0 +-  6.8    49.6 +-  8.1"),
    ("Unseen real images score 7.80", "s09_is",
     "unseen real  : Inception score (our classifier)  7.80"),
    ("Its Inception score is 9.64", "s09_is",
     "one per class: Inception score (our classifier)  9.64, FID  258.6"),
    ("prefers model A in 44.6", "s10_2afc", "prefers model A in 0.446 of 5,000 pairs"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_bias_csv():
    rows = list(csv.DictReader((FIG / "bias.csv").open()))
    for key in ("a", "b"):  # both fall by about 18 points from 250 to 10,000
        assert 17.5 < float(rows[0][key]) - float(rows[-1][key]) < 19
    assert all(float(r["a"]) + float(r["a_sd"]) < 75 for r in rows)  # inside the axis


def test_ranks_csv():
    rows = list(csv.DictReader((FIG / "ranks.csv").open()))
    assert (rows[0]["rA"], rows[0]["rB"]) == ("2", "1")
    assert all((r["rA"], r["rB"]) == ("1", "2") for r in rows[1:])
    assert rows[1]["rVAEhalf"] == "4" and rows[2]["rVAEhalf"] == "3"


def test_power_csv():
    rows = {int(r["trials"]): float(r["power"]) for r in csv.DictReader((FIG / "power.csv").open())}
    assert rows[400] < 0.8 < rows[800]
