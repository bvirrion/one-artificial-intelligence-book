"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/16-probability-by-simulation.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("The simulation gives 0.16775", "s02_events", "simulated: 0.16775"),
    ("counting gives $6/36 = 0.16667$", "s02_events", "6 of 36 = 0.16667"),
    ("The last column stays near 0.37", "s03_error", "0.374"),
    ("At 23 people, 0.5071 simulated, and 0.5073 exact", "s04_birthdays", "simulated 0.5071  exact 0.5073"),
    ("253 pairs", "s04_birthdays", "pairs among 23: 253"),
    ("The plain sum, 0.3333", "s05_complement", "twice: 0.333304"),
    ("triples the chance of 11", "s06_condition", "P(A) = 0.0556  P(A | B) = 0.1665"),
    ("One third, against two thirds", "s07_reversed", "0.333"),
    ("One third, then one half", "s08_children", "0.3338"),
    ("switching wins 0.666", "s09_doors", "switch wins: 0.6659"),
    ("it wins 0.499", "s09_doors", "switch wins: 0.4986"),
    ("the triple fails: 0 against 0.125", "s10_independent", "all three: P 0.0000  product 0.1250"),
    ("Ten sixes", "s11_reseed", "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"),
    ("a row in about 46\\,656", "s13_empty", "a row in about 46656"),
    ("0.0499 against 0.0195", "s14_conditional", "P(both) 0.0499  product 0.0195"),
    ("0.481, not the 0.384", "s15_stages", "simulated: 0.4812"),
    ("0.481, not the 0.384", "s15_stages", "no shared bag: 0.3844"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
