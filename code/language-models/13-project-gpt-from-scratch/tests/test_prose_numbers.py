"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/13-project-gpt-from-scratch.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The base model has 942\\,848 parameters and sees 11.3 million tokens", "s01_config",
     "11,000 steps of B=8: 11,264,000 tokens, 3.04 epochs"),
    ("on two sequences of 96 tokens", "s02_shapes", "head                       (2, 96, 528)"),
    ("The lab's model passes all seven", "s03_tests", "repeatable  ok"),
    ("Each mutant fails exactly one test, its own", "s04_mutants",
     "listed blocks                 ok         ok         ok         ok         ok       FAIL         ok"),
    ("4.1 million tokens, 9.9\\,\\% held out", "s05_corpus", "val 405,583 (9.9%)"),
    ("The quantitative-finance books are 40\\,\\% of the training text", "s05_corpus", "1,487,232  176,195      40.1%"),
    ("0.025 and 0.051 nats between training and validation", "s06_gap", "3.04   2.466  2.518  0.051"),
    ("The small model ends at 2.924 on all of validation, behind the 3-gram mixture's 2.904 and far behind back-off's "
     "2.566", "s07_small", "small on all of val 2.924; 3-gram mixture 2.904; back-off 2.566"),
    ("Five seeds spread over 0.007, with a standard deviation of 0.003", "s08_seeds",
     "standard deviation 0.0031  range 0.0070"),
    ("Seed 1 reproduces the cached run's digest", "s08_seeds", "seed 1: val 2.9237  digest 6a5b95086912"),
    ("by 0.013 to 0.020", "s08_seeds", "seed 2: val 2.9167"),
    ("The clip at 1 acted at 21 of the 110 logged steps", "s09_recipe", "110 logged, 21 above 1.0"),
    ("4.37 against 3.99 in the fourth hundred, with gradient norms up to 6.9", "s10_warmup",
     "warm-up   0: mean loss by hundred steps 5.19  4.70  4.54  4.37; largest norm 6.9"),
    ("no warm-up is worst of all, 4.82", "s10_warmup", "5.31  5.08  4.95  4.82"),
    ("its rate has only reached $7 \\times 10^{-3}$", "s10_warmup", "peak 1e-02, warm-up 550"),
    ("2.5175 nats per token, 1.83 bits per character", "s11_base", "report 2.5175, recomputed 2.5175"),
    ("0.048 nats per token below back-off", "s12_ladder", "base against back-off: 0.048 nats per token"),
    ("In bits per character the margin is 0.035", "s12_ladder", "base                 2.518               1.828"),
    ("Four threads give another digest, and the same validation loss to six decimals", "s15_threads",
     "4 thread(s): digest a22e5cd87e01  val after 20 steps 6.081705"),
    ("the position table has 128 rows, the new model wants 256", "s16_mismatch", "torch.Size([256,"),
    ("No question gets an answer and no sum gets its result", "s14_limits",
     "sums answered with the right number first: 0 of 5"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(1.863 - 1.828, 3) == 0.035 and round(0.035 / 1.863, 2) == 0.02
    assert round(2.9036 - 2.9237, 3) == -0.020 and round(2.9167 - 2.9036, 3) == 0.013
    assert 0.013 / 0.0031 > 4 and 0.020 / 0.0031 < 7
    assert round(4.37 - 3.99, 2) == 0.38 and round(4.82 - 3.97, 2) == 0.85
    assert "0.38 nats higher at the recipe's peak and 0.85 higher at five times it" in TEX
    assert round(2e-3 * 0, 3) == 0 and round(1e-2 * 400 / 550, 4) == 0.0073
    assert 0.048 / 0.003 > 10 and "more than ten of them" in TEX
