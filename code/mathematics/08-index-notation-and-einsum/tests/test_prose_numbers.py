"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/08-index-notation-and-einsum.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("its numbers miss by 5.7", "s10_swapped", "largest gap: 5.722"),
    ("(A B) C costs 7\\,500, against 75\\,000 and 250\\,000", "s11_path", "(A B) C multiplies: 7500"),
    ("(A B) C costs 7\\,500, against 75\\,000 and 250\\,000", "s11_path", "A (B C) multiplies: 75000"),
    ("(A B) C costs 7\\,500, against 75\\,000 and 250\\,000", "s11_path", "all four letters at once: 250000"),
    ("15\\,000 is twice the 7\\,500", "s11_path", "Optimized FLOP count:  1.500e+04"),
    ("750\\,000 is three times the 250\\,000", "s11_path", "Naive FLOP count:  7.500e+05"),
    ("head 0's first token holds 0 to 3, and its second holds 4 to 7", "s12_heads", "[ 4  5  6  7]"),
    ("63 rows cannot be cut in 16s", "s13_patches", "63 rows:  Shape mismatch"),
    ("The patch at index 5 is the one you would expect", "s13_patches", "patch 5 is rows 16-31, columns 16-31: True"),
    ("a million numbers", "s06_batch_dot", "(1000, 1000)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
