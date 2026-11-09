"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/07-causal-self-attention.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("validation loss of 3.63", "s10_train", "val  3.63"),
    ("The second finishes at 0.15", "s11_no_mask", "val  0.15"),
    ("final validation loss 3.63 against a baseline of 3.69", "s10_train", "baseline scores 3.69"),
    ("The validation loss is 0.15", "s11_no_mask", "val  0.15"),
    ("the last position is 4.86", "s11_no_mask", "last position  4.86"),
    ("its largest weight is only 0.32", "s12_where_it_looks", "with weight 0.32"),
    ("final validation loss is 3.73 against 3.63", "s17_no_scale", "val  3.73"),
    ("loss of $\\ln 512$", "s09_model", "score 6.24"),
    ("About 80 thousand parameters", "s09_model", "80384 parameters"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_seventy_spaces():
    assert "seventy spaces" in TEX
    last = (OUT / "s11_no_mask.txt").read_text(encoding="utf8").splitlines()[-1]
    assert last == "'The" + " " * 71 + "'"


def test_loss_ratio_and_share():
    assert "fallen by a factor of 24" in TEX and round(3.63 / 0.15) == 24
    assert "$4.86/32 = 0.152$" in TEX and round(4.86 / 32, 3) == 0.152


def test_heatmap_diagonal():
    assert "a weight of at least 0.86 on the diagonal" in TEX
    path = ROOT / "figdata/language-models/07-causal-self-attention/weights_masked.csv"
    rows = list(csv.DictReader(path.open()))
    assert min(float(r["w"]) for r in rows if r["x"] == r["y"]) >= 0.86
