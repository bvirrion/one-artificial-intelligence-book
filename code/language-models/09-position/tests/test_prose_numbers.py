"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/09-position.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("It scores 3.42, worse than with positions", "s01_no_position", "val  3.42"),
    ("3.42 on validation, against 3.11", "s04_learned", "val  3.11"),
    ("Logits up to 8.38 in size move by $1.9 \\times 10^{-6}$", "s02_shuffle", "largest change after the shuffle: 1.9e-06"),
    ("Still 3.39, but the shuffle now moves the logits by 0.17", "s03_two_blocks", "shuffle: 1.7e-01"),
    ("3.11, and the shuffle now moves the logits by 1.5", "s04_learned", "shuffle: 1.5e+00"),
    ("3.13, against 3.11 for learned positions", "s07_sinusoid_model", "val  3.13"),
    ("Without position, 2.189", "s08_copy_task", "none      2.189"),
    ("RoPE scores 3.09, 0.02 better", "s10_rope", "val  3.09"),
    ("3.07: no worse, slightly better", "s11_rope_values", "val  3.07"),
    ("the further they go, from 4.30 to 6.26", "s12_extend", "sinusoid   3.31  3.17  3.11  3.20  4.30  5.16  5.64  6.26"),
    ("3.21 against 3.13, then degrades to 4.51", "s12_extend", "rope       3.25  3.07  2.99  3.13  3.21  3.98  4.38  4.51"),
    ("RoPE scores 3.07 with both seeds", "s13_table", "rope        3.070   3.073"),
    ("the learned table 3.10 and 3.12", "s13_table", "learned     3.095   3.115"),
    ("the sinusoids 3.14 with both", "s13_table", "sinusoid    3.141   3.141"),
    ("3.095 against 3.11", "s13_table", "learned     3.095"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
