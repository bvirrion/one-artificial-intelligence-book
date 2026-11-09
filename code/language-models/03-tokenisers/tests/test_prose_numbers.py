"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/03-tokenisers.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("comes to 3.685", "s14_swapped", "tokens with A: loss 3.685"),
    ("The loss is 6.885", "s14_swapped", "tokens with B: loss 6.885"),
    ("scores 6.238", "s14_swapped", "a uniform guess: 6.238"),
    ("only 46 of the 256", "s14_swapped", "same pair at the same rank: 46"),
    ("183 of them", "s14_swapped", "183 pairs in common"),
    ("from 44 to 40", "s03_merge", "44 -> 40"),
    ("from 44 tokens to 18", "s04_ten", "length now 18"),
    ("27\\,166, against 27\\,186", "s08_pieces", "27166 tokens after 40"),
    ("has 2\\,081 different", "s08_pieces", "2081 different pieces"),
    ("112\\,820 pieces hold only 11\\,515", "s09_cache", "112820 pieces, 11515 different"),
    ("about 2.2 characters", "s11_vocab_curve", "512                 0.458"),
    ("Nine per cent more", "s13_wrong_order", "+9.03%"),
    ("929 of the 2\\,410", "s13_wrong_order", "929 of 2410"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
