"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/15-choosing-hyperparameters.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("46 models from 2019 to 2024", "s01_table", "46 models from 10 families, 2019 to 2024"),
    ("the feed-forward width for 25 models, the vocabulary for 30", "s01_table", "'d_ff': 25, 'vocab': 30"),
    ("Head widths take six values from 32 to 256", "s02_ratios", "values [32, 64, 80, 96, 128, 256]"),
    ("The aspect ratio runs from 33 to 205", "s02_ratios", "from 33 (GPT-2 1542M) to 205 (Gopher family 280B)"),
    ("is a median 91\\,\\% of a model's reported parameters, and 99\\,\\% of OPT-175B's", "s02_ratios",
     "to 0.99 (OPT-175B), median 0.91"),
    ("Pythia 70M, at 27\\,\\%", "s02_ratios", "from 0.27 (Pythia 70M)"),
    ("$d$ grows like $N^{1.28}$", "s03_fit", "log d = 3.57 + 1.28 log N over 46 models; R^2 0.83"),
    ("a third as wide as the line predicts", "s03_fit", "GPT-2 1542M (0.32x)"),
    ("the widest and shallowest shape is best by 0.17 and the deepest is worst by 0.36", "s04_depth_width",
     " 96   1        111,648         219,168   3.164  3.172  3.158   3.164"),
    ("by 0.17 and the deepest", "s04_depth_width", " 32   8        100,672         136,512   3.691  3.687  3.711   3.697"),
    ("one head of width 64 is best and eight heads of width 8 worst, by 0.029", "s05_heads", "3.332  0.010"),
    ("by 0.029, against seed ranges", "s05_heads", "3.361  0.019"),
    ("builds a model of 167\\,076 parameters", "s06_heads_crash", "patched   d=63, 3 heads of 21: 167,076 parameters"),
    ("A ratio of 2 at $d = 78$ is best by 0.070", "s07_ff_ratio", "3.266  0.010"),
    ("185\\,952, 171\\,264 and 157\\,400 parameters", "s07_ff_ratio", "157,400"),
    ("3.336, 3.810 and 4.154 nats", "s08_vocab_tokens", "4.154"),
    ("405\\,583, 332\\,716 and 286\\,672", "s08_vocab_tokens", "286,672"),
    ("36.5~ms against 23.6", "s08_vocab_tokens", "36.5"),
    ("2.42, 2.27 and 2.13 bits", "s09_vocab_chars", "2.1313"),
    ("2.81 characters per token against 1.99", "s09_vocab_chars", "2.812"),
    ("8e-3 wins on every seed", "s10_seed_trap", "seed 3 picks 8e-03: lead +0.0657 on its seed, +0.0747 on fresh seeds"),
    ("by 0.0049, 0.0109 and 0.0035 on the seed that chose it", "s10_seed_trap",
     "seed 2 picks 5e-03: lead +0.0109 on its seed, -0.0015 on fresh seeds"),
    ("$-0.0025$, $-0.0015$ and $+0.0022$", "s10_seed_trap", "+0.0022 on fresh seeds"),
    ("For our base model it suggests 3 layers of 160", "s11_recipe", "recipe (3, 160, 5) against ours (4, 128, 4)"),
    ("matches OPT-1.3B's depth and width", "s11_recipe",
     "OPT-1.3B           1,207,959,552    24   2048  16        24   2048  32"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(3.336 - 3.164, 2) == 0.17 and round(3.697 - 3.336, 2) == 0.36
    assert round(3.361 - 3.332, 3) == 0.029 and round(3.336 - 3.266, 3) == 0.070 and round(3.436 - 3.336, 3) == 0.100
    assert round(2.4217 - 2.1313, 2) == 0.29 and round(405_583 / 286_672 - 1, 2) == 0.41
    assert 1120 * 96 == 219_168 - 111_648 and round(219_168 / 136_512 - 1, 2) == 0.61
    assert round(64 * 1500 * 16 / 3_710_719, 1) == 0.4 and 171_264 - 167_076 == 4_188
    assert round(3.336 - (3.2459 + 3.2340 + 3.2460) / 3, 2) == 0.09
