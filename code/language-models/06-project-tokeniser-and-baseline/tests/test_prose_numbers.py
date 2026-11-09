"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/06-project-tokeniser-and-baseline.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("scores 2.650 nats per", "s11_leak", "3             3.808                  2.650"),
    ("the same model scores 3.808", "s11_leak", "3.808"),
    ("567\\,218 characters in 1\\,408 paragraphs", "s01_corpus", "567218 characters, 1408 paragraphs"),
    ("The digest, 3f64371a1650", "s01_corpus", "sha256 3f64371a1650"),
    ("2.15 characters per", "s03_stats", "2.15 characters per token"),
    ("177 tokens never appear", "s03_stats", "never used: 177 tokens"),
    ("All 1\\,408 paragraphs", "s04_roundtrip", "1408 of 1408"),
    ("scores 3.717, against 3.691", "s05_split", "every tenth block held out: 3.717"),
    ("our sample and tokeniser it is 3.691", "s06_bigram", "by hand 3.691, the lab's 3.691"),
    ("6.238 for a uniform guess", "s06_bigram", "uniform 6.238"),
    ("at 3.808, is already worse", "s07_ngram", "3  3.808"),
    ("On validation: 3.445", "s08_em", "on validation: 3.445"),
    ("KeyError: (294, 275, 283)", "s09_backoff_crash", "KeyError: (294, 275, 283)"),
    ("scores 3.021 on all of validation", "s10_backoff", "all of validation: 3.021"),
    ("At $k = 100$, 5.785", "s12_big_k", "100.0: bigram 5.785"),
    ("$k = 1\\,000$, 6.164", "s12_big_k", "1000.0: bigram 6.164"),
    ("back-off reaches 2.566", "s13_ladder", "'backoff': 2.566"),
    ("best rung is back-off at 3.011", "s13_ladder", "'backoff': 3.011"),
    ("3\\,710\\,719 and 405\\,583", "s15_digest", "3710719 405583"),
    ("1.368 against 3.937", "s17_vocab_sweep", "1.368"),
    ("1.974 against 2.015 bits", "s17_vocab_sweep", "1024               0.355            3.937           2.015"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_every_mutant_is_caught_and_the_right_code_passes():
    lines = (OUT / "s16_mutants.txt").read_text(encoding="utf8").splitlines()[1:]
    assert lines[0].endswith("fails: []") and all(not line.endswith("fails: []") for line in lines[1:])
