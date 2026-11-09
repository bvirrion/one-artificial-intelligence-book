"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/02-vectors.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("\\emph{the, a, of, and, it}", "s09_nearest_by_dot", "acid -> ['the', 'a', 'of', 'and', 'it']"),
    ("\\emph{acids, sugars, chain, codons, sequence}", "s12_cosine", "acid -> ['acids', 'sugars', 'chain', 'codons', 'sequence']"),
    ("about 96\\,000 words", "s08_counts", "96280 words"),
    ("\\emph{amino, gives, base}", "s08_counts", "acid [('amino', 7), ('gives', 3), ('base', 3)"),
    ("Two rows of 0", "s11_cosine_nan", "number of nan in the row: 2"),
    ("\\emph{develops} and \\emph{cdk}", "s11_cosine_nan", "words without counts: ['develops', 'cdk']"),
    ("the nearest word to \\emph{acid} is \\emph{develops}", "s11_cosine_nan", "nearest to acid by argmax: develops"),
    ("(0.641 against 0.213)", "s12_cosine", "acid and the: cos 0.213"),
    ("1\\,314 against 144", "s12_cosine", "dot 1314"),
    ("\\emph{gravitational} and \\emph{total}, but also \\emph{corrosion}", "s12_cosine", "energy -> ['corrosion', 'gravitational', 'mixed', 'neighbours', 'total']"),
    ("\\emph{water} gets \\emph{and, the, it}", "s12_cosine", "water -> ['and', 'the', 'it', 'with', 'which']"),
    ("the mean is 0.03", "s14_all_pairs", "mean cosine over all pairs: 0.0334"),
    ("correlation of the logarithms is 0.89", "s10_why_dot_fails", "correlation of log count and log norm: 0.8947"),
    ("about 27 times as long", "s12_cosine", "norms 10.6 and 580.2"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_two_words_with_norm_zero_left_out_of_the_chart():
    with open(ROOT / "figdata/mathematics/02-vectors/norm_count.csv", encoding="utf8") as f:
        assert len(list(csv.DictReader(f))) == 1998
    assert "2 words of norm 0" in TEX


def test_chart_spreads_in_the_caption():
    assert "at $d = 10$ is 0.32 and at $d = 1\\,000$ is 0.032" in TEX
    assert round(1 / 10**0.5, 2) == 0.32 and round(1 / 1000**0.5, 3) == 0.032
