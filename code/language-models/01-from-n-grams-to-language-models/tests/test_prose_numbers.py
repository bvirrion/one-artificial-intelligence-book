"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/01-from-n-grams-to-language-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("means never wrong, is 1.006", "s10_ngram", "20    502650       1.006"),
    ("96 of every 100 windows", "s12_copying", "n=20 copied 0.959"),
    ("scores 3.07 on the text it counted", "s10_ngram", " 5     34084       3.066"),
    ("with the same allowance, 4.95", "s10_ngram", "0.069        4.95"),
    ("it comes to 76.5", "s10_ngram", "0.987       76.50"),
    ("Only 1\\,728 of the 6\\,241", "s02_counts", "1728 different pairs, out of 6241"),
    ("in 545 cases of 547", "s03_table", "547 times"),
    ("Training scores 2.402", "s06_loss_zero", "train loss 2.402"),
    ("A loss of 2.379 nats", "s09_perplexity", "loss 2.379 nats"),
    ("from 79 choices to fewer than 11", "s09_perplexity", "perplexity 10.79"),
    ("502\\,650 rows for 510\\,496 positions", "s10_ngram", "502650"),
    ("risen from 4.95 to 14.89", "s10_ngram", "14.89"),
    ("The blend scores 4.208", "s13_interpolate", "held-out half 4.208"),
    ("against 4.985 for the best single order", "s13_interpolate", "order 5 alone, k=0.1: held-out half 4.985"),
    ("3.975 on the held-out half", "s14_backoff", "held-out half 3.975"),
    ("1.99 against 2.27 bits per character", "s16_compare", "2.27 bits per character"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_copied_chart_matches_the_step():
    data = (ROOT / "figdata/language-models" / HERE.name / "copied.csv").read_text().splitlines()
    assert "20,0.9588" in data
