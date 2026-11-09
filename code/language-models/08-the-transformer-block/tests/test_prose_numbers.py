"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/08-the-transformer-block.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("on average 0.867 of each", "s01_start", "weight on its own token: 0.867"),
    ("The same 3.63 as chapter~7", "s01_start", "val  3.63"),
    ("3.40, down from 3.63", "s02_residual", "val  3.40"),
    ("falls from 0.867 to 0.575", "s02_residual", "weight on its own token: 0.575"),
    ("the first loss, 6.60", "s02_residual", "val  6.60"),
    ("3.17, another 0.23", "s03_feed_forward", "val  3.17"),
    ("33\\,088 new parameters", "s03_feed_forward", "113472 parameters"),
    ("is now 0.003", "s03_feed_forward", "weight on its own token: 0.003"),
    ("3.19, against 3.17", "s04_ff_residual", "val  3.19"),
    ("Two heads score 3.17", "s05_heads", "val  3.17"),
    ("refuses 2\\,048 numbers in a shape of 2\\,016", "s06_divide", "shape '[1, 32, 3, 21]' is invalid for input of size 2048"),
    ("A validation loss of 1.89", "s07_transpose_bug", "val  1.89  val, last position  3.82"),
    ("{3.12, against 3.17", "s08_post_norm", "val  3.12"),
    ("{3.13. With one block", "s09_pre_norm", "val  3.13"),
    ("falls from 0.168 to 0.075", "s13_grad_norms", "[0.1681, 0.1482, 0.1224, 0.0746]"),
    ("0.0077 at every block", "s13_grad_norms", "post-norm    0.0077 0.0076"),
    ("3.136, 3.070 and 3.035", "s10_stack", "all of validation 3.035"),
    ("267\\,136 parameters", "s10_stack", "N = 4: 267136 parameters"),
    ("5.264 on all of validation", "s11_deep_no_res", "all of validation 5.264"),
    ("A loss of 0.34, and 0.318", "s12_norm_dim", "all of validation 0.318"),
    ("but 4.53 at the last position", "s12_norm_dim", "last position  4.53"),
    ("The one key the lab doesn't take is our mask", "s15_block_module", "unexpected_keys=['attention.future']"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_every_second_seed_is_within_two_hundredths():
    first = [3.63, 3.40, 3.17, 3.19, 3.17, 3.12, 3.13, 3.07, 3.03]
    rows = (OUT / "s14_second_seed.txt").read_text(encoding="utf8").splitlines()[2:]
    second = [float(row.split()[-1]) for row in rows]
    assert len(second) == 9 and max(abs(a - b) for a, b in zip(first, second, strict=True)) <= 0.0201
