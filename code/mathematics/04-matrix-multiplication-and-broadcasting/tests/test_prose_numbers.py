"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/04-matrix-multiplication-and-broadcasting.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("the best slope it finds on data that clearly slopes upward at 3 is 0", "s13_grid", "slope minimising the buggy loss: 0.0"),
    ("finds a slope of 2.95", "s13_grid", "slope minimising the true loss:  2.95"),
    ("at slope 0 the two losses are equal", "s13_grid", "true loss at slope 3 and slope 0:  0.0843 2.9434"),
    ("at slope 0 the two losses are equal", "s13_grid", "buggy loss at slope 3 and slope 0: 5.8588 2.9434"),
    ("\\texttt{pred - y} has 40\\,000 entries", "s12_the_bug", "pred - y has shape (200, 200)"),
    ("a factor of about 70", "s12_the_bug", "buggy loss: 5.8588"),
    ("a factor of about 70", "s12_the_bug", "true loss:  0.0843"),
    ("Shapes $(2, 3)$ and $(3, 4)$ give $(2, 4)$", "s03_loops", "A @ B has shape (2, 4)"),
    ("$(5, 1, 3)$ and $(4, 1)$", "s09_broadcast", "(5, 1, 3)   (4, 1)    -> (5, 4, 3)"),
    ("$(1000, 1)$ against $(1000,)$", "s09_broadcast", "(1000, 1)   (1000,)   -> (1000, 1000)"),
    ("four times the multiplications", "s15_chain", "ratio 4.00"),
    ("differ fourfold", "s15_chain", "ratio 4.00"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_memory_of_the_gaps():
    assert 800 * 800 * 16 * 8 / 1e6 == pytest.approx(82, abs=0.2)
    assert "about 82 megabytes" in TEX
