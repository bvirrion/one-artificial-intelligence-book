"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the number is in the output.
The steps read cached runs; their digits are the laptop's, so the checks against outputs are `reference`. Step
times are quoted only as ratios that every capture has shown, and are not checked here."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/21-long-context.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/21-long-context"

CLAIMS = [
    ("2.1, 8.4, 33.6, 134.2 and 536.9~MB", "s01_grow", "2048"),
    ("2.1, 8.4, 33.6, 134.2 and 536.9~MB", "s01_grow", "536.9"),
    ("The first token of a window, predicted from nothing, costs 3.80 nats", "s02_loss_flat", "position 0           3.7980"),
    ("with one to seven tokens before it, 2.74", "s02_loss_flat", "positions 1 to 7     2.7351"),
    ("2.4647 for positions 8 to 31 and 2.4515 for the last 32", "s02_loss_flat", "positions 96 to 127  2.4515"),
    ("only 0.008 nats below positions 32 to 63", "s02_loss_flat", "positions 32 to 63   2.4592"),
    ("validation loss of 2.52", "s02_loss_flat", "validation loss 2.5175"),
    ("The base model's recall is 0.000", "s03_needle", "recall 0.000"),
    ("Recall jumps from 0.237 at step 20 to 1.000 at step 30", "s04_needle_train", "step  20   loss 6.282   recall 0.237"),
    ("Recall jumps from 0.237 at step 20 to 1.000 at step 30", "s04_needle_train", "step  30   loss 5.216   recall 1.000"),
    ("whether its code lies 9 tokens back or 55", "s04_needle_train", "needle 32 to 55 back: recall 1.000"),
    ("its prose loss is 0.036 above full attention's", "s05_needle_far", "full       3.0558"),
    ("its prose loss is 0.036 above full attention's", "s05_needle_far", "window     3.0914"),
    ("its recall in that band, 0.283, is a guess", "s05_needle_far", "1.000    0.283    0.250    0.264"),
    ("reads 81.6 keys a query on average, against 256.5", "s06_sparse", "81.6 a query on average"),
    ("the window only 127", "s06_sparse", "64 keys, 127 through two layers"),
    ("0.413, 0.333 and 0.350 in the three far bands", "s06_sparse", "1.000    0.413    0.333    0.350"),
    ("2.632 on validation against full attention's 3.316", "s07_compressed", "val 2.632"),
    ("2.632 on validation against full attention's 3.316", "s07_compressed", "val 3.316"),
    ("Linformer fails at the first position", "s08_compressed_leak", "depends on later tokens"),
    ("its recall there is 0.348, 0.250 and 0.218", "s08_compressed_leak", "1.000    0.348    0.250    0.218"),
    ("prose loss past position 64 is 7.06 nats", "s09_position_limits", "1.000       4.1563         7.0598"),
    ("falls to 0.905 at 256 and 0.555 at 512", "s09_position_limits", "0.905"),
    ("falls to 0.905 at 256 and 0.555 at 512", "s09_position_limits", "0.555"),
    ("the prose loss past 64 is 4.8 to 4.9", "s09_position_limits", "4.8231"),
    ("the prose loss past 64 is 4.8 to 4.9", "s09_position_limits", "4.8977"),
    ("\\texttt{IndexError: index out of range in self}", "s09_position_limits", "IndexError: index out of range in self"),
    ("the window's 3.0914, the compressed design's 3.0755 and the sparse design's 3.1111", "s10_table", "3.1111"),
    ("the sparse model's recall at 128 tokens back and more", "s10_table", "0.344"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    rows = list(csv.DictReader(open(FIG / "recall.csv")))
    assert len(rows) == 16 and all(r["full"] == "1.000" for r in rows)
    assert all(float(r[d]) == 1.0 for r in rows[:2] for d in ("window", "sparse", "compressed"))
    budget = {r["design"]: r for r in csv.DictReader(open(FIG / "budget.csv"))}
    assert budget["sparse"]["far"] == "0.344" and budget["full"]["far"] == "1.000"
    grow = list(csv.DictReader(open(FIG / "grow.csv")))
    assert [g["attention"] for g in grow] == ["2.1", "8.4", "33.6", "134.2", "536.9"]
    mask = list(csv.DictReader(open(FIG / "mask.csv")))
    assert sum(r["kind"] == "1" for r in mask) > 0 and len(mask) == 400


def test_derived_numbers():
    assert 128 * 2048**2 == 536_870_912 and round(128 * 8192**2 / 1e9, 1) == 8.6
    assert round(536.9 / (536.9 + 98.5) * 6, 1) == 5.1  # five bytes in six
    assert round(2.4592 - 2.4515, 3) == 0.008 and round(3.0914 - 3.0558, 3) == 0.036
    assert round(3.316 - 2.632, 2) == 0.68 and round(1 / 8 + 7 / 8 / 4, 3) == 0.344
    assert round(2 * __import__("math").log(528), 1) == 12.5 and round(__import__("math").log(528), 2) == 6.27
    assert round(3.1111 - 3.0558, 4) < 0.06 and 64 + 7 * 8 == 120
    for phrase in ("$128\\,T^2$ bytes, 537~MB at $T = 2\\,048$", "five bytes in six", "8.6~GB",
                   "$2 \\ln 528 = 12.5$", "$\\ln 528 = 6.27$", "$1/8 + 7/8 \\times 1/4 = 0.344$",
                   "for a model of 167\\,168 parameters", "0.68 nats lower in 600 steps"):
        assert phrase in TEX, phrase
