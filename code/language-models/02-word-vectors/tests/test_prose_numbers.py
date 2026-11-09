"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/02-word-vectors.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the method scores 83\\,\\%", "s10_analogy", "plural            132 0.826"),
    ("That scores 84\\,\\%", "s12_baseline", "plural            0.841"),
    ("The nearest word to that vector is \\texttt{cell}", "s10_analogy", "svd atoms - atom + cell: ['cell', 'cells'"),
    ("the 187 commonest words", "s03_ppmi", "raw counts 187"),
    ("moves from 187 to 795", "s03_ppmi", "PPMI 795"),
    ("the 10\\,000 commonest cover 97\\,\\%", "s01_words", "cover 0.9706"),
    ("probability 0.106", "s07_subsample", "kept with probability 0.106"),
    ("from 4.16 to infinity in 38 steps", "s08_too_fast", "step 38: loss inf"),
    ("74\\,\\% of answers are $b$ and 17\\,\\% are $a^*$", "s11_no_exclude", "svd {'b': 0.737, 'a*': 0.171"),
    ("right on its own in 4\\,\\% of questions", "s11_no_exclude", "'right': 0.042"),
    ("the margin is $-0.015$", "s12_baseline", "-0.015"),
    ("at 28\\,\\% against 0", "s10_analogy", "symbol            110 0.282"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_chart_agrees_with_the_audit():
    data = (ROOT / "figdata/language-models" / HERE.name / "accuracy.csv").read_text()
    assert "0,plural,0.826,0.015,0.841" in data
    assert "3,symbol,0.282,0.182,0.000" in data
