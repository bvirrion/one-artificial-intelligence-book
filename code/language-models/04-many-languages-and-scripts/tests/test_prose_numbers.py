"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/04-many-languages-and-scripts.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("In English it costs 230", "s10_same_paragraph", "230 tokens"),
    ("In French it costs 324", "s10_same_paragraph", "324 tokens"),
    ("In Arabic 609", "s10_same_paragraph", "609 tokens"),
    ("and in Hindi 1\\,051, which is 4.57 times", "s10_same_paragraph", "1051 tokens   4.57"),
    ("Hindi 4.65", "s08_english_tok", "2.387     0.993        4.65"),
    ("Arabic pays 2.8", "s08_english_tok", "1.699     0.989        2.78"),
    ("468 copies", "s04_decomposed", "468 of 473"),
    ("Hindi falls from 4.65 times English to 1.11", "s11_own_tok", "hi     20939"),
    ("Hindi falls to 1.42", "s12_mixed_tok", "fairness ratio 1.42"),
    ("33 of the 256", "s12_mixed_tok", "'Devanagari': 33"),
    ("18\\,922", "s11_own_tok", "en     18922"),
    ("22\\,477", "s12_mixed_tok", "en     22477"),
    ("Equal bytes makes things worse: 1.71", "s13_equal_share", "fairness 1.71"),
    ("gives 1.21", "s13_equal_share", "hi 1.12 ar 1.21  fairness 1.21"),
    ("needs only 1.04 times", "s14_model_loss", "hi             3.054"),
    ("17 to 20 kB", "s14_model_loss", "fr             4.067          0.594               3.483                     19.63"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
