"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/06-eval-harnesses.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/06-eval-harnesses"

CLAIMS = [
    ("B scored 0.858, A 0.842", "s12_harness", "A                tasks          all          0.842"),
    ("B scored 0.858, A 0.842", "s12_harness", "B                tasks          all          0.858"),
    ("and B leads by 27 points", "s05_parser_flip", "exact, system:      B - A: 0.270"),
    ("the two tie: 366 items each", "s05_parser_flip", "A, exact -> normalised:  pass->pass 0  fail->pass 366"),
    ("the two tie: 366 items each", "s05_parser_flip", "normalised, system: B - A: 0.000"),
    ("and A leads by 41", "s05_parser_flip", "brackets, system:   B - A: -0.415"),
    ("B passes 515 of 600, chapter~1's 0.858", "s01_loop", "B passes 515 of 600: score 0.858"),
    ("Raw: about 0.04 for every model", "s02_formats", "B            0.858     0.048     0.270     0.702"),
    ("0.270 for B and 0.000 for A", "s02_formats", "A            0.842     0.040     0.000     0.613"),
    ("The one-shot prompt costs B 16 points and A 23", "s02_formats", "B-lora       0.477     0.047"),
    ("Spreads from 0.097 to 0.842", "s03_format_spread", "  B-lora  0.097"),
    ("Spreads from 0.097 to 0.842", "s03_format_spread", "  A       0.842"),
    ("B and A keep theirs, with a gap from 1.7 to 27 points", "s03_format_spread",
     "B - A            chat +0.017  system +0.270  one-shot +0.088  order kept"),
    ("A puts 587 replies of 600 in brackets and B 168", "s04_parse", "A: 587 of 600 replies in brackets"),
    ("A puts 587 replies of 600 in brackets and B 168", "s04_parse", "B: 168 of 600 replies in brackets"),
    ("normalised, 0.610, the same as B", "s04_parse", "A              0.000       0.610       0.603       0.597"),
    ("The model change: $+0.017$, $p = 0.25$", "s05_parser_flip",
     "model change, chat format: B - A: 0.017 [-0.012, 0.045]  p 0.251"),
    ("204 of B's items and 366 of A's move from fail to pass", "s05_parser_flip",
     "B, exact -> normalised:  pass->pass 162  fail->pass 204  pass->fail 0"),
    ("$p$ below $10^{-49}$ twice", "s05_parser_flip", "p 4.16e-50"),
    ("$p$ below $10^{-49}$ twice", "s05_parser_flip", "p 3.3e-72"),
    ("The second scores 0.188 and logs 432 replies with no brackets", "s06_crash",
     "score 0.188 [0.157, 0.220]  scored 0 and logged: 432"),
    ("\\texttt{AttributeError: 'NoneType' object has no attribute 'group'}", "s06_crash",
     "run stopped: 'NoneType' object has no attribute 'group'"),
    ("B scores 0.777 on average instead of 0.858", "s07_decoding",
     "B  greedy 0.858   t=0.7 by seed 0.762 0.773 0.792 0.782 0.778   mean 0.777 sd 0.011"),
    ("almost a third of the items pass on some seeds", "s07_decoding", "failed on others: 183 of 600"),
    ("from $-1.0$ to $+3.0$ points", "s07_decoding", "B - A at t=0.7, by seed: -0.010 -0.008 +0.030 +0.003 +0.007"),
    ("Greedy replies do not change with the batch size", "s08_batch",
     "greedy, batch 16 vs 64: 0 replies differ; batch 1 vs 64: 0"),
    ("the logits move by $1.8 \\times 10^{-5}$ at most, and the closest call between the two most likely tokens is "
     "0.033 apart", "s08_batch", "max difference 1.8e-05; smallest top-2 margin 0.033"),
    ("Sampled replies change on 140 items", "s08_batch", "t=0.7 seed 0, batch 1 vs 64: 140"),
    ("B's wrong ``13'' for $7+5$ becomes a right ``12''", "s08_batch", "'What is 7+5?'                           '13' -> '12'"),
    ("B scores 0.842, A's score, and the model is never asked", "s09_naive_cache", "B  score 0.842  model asked 0 times"),
    ("B is asked all 600 items and scores 0.858; asked again, 0 times", "s10_cache_key",
     "B  t=0.0  seed 0  score 0.858  model asked 0 times"),
    ("The records differ only in \\texttt{seconds}", "s11_rerun", "fields that differ: {'seconds': 600}"),
    ("The last-word script scores 0.423", "s13_recorded", "all           0.423 [0.384, 0.463]  n 600"),
    ("two of the six families are solved by copying the last word", "s13_recorded", "echo          1.000"),
    ("and so is half of \\texttt{compare}", "s13_recorded", "compare       0.540"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.858 - 0.702, 3) == 0.156 and round(0.842 - 0.613, 3) == 0.229  # 16 and 23 points
    assert round(0.603 - 0.000, 2) == 0.60 and round(0.188 - 0.270, 3) == -0.082  # 60 and 8 points
    assert round(0.858 - 0.777, 3) == 0.081 and round(0.842 - 0.773, 3) == 0.069  # about 8 points
    assert round(0.792 - 0.762, 3) == 0.030 and 183 / 600 > 0.3
    assert round(0.858 - 0.270, 2) == 0.59 and round(0.858 - 0.477, 3) == 0.381  # 59 and 38 points
    assert "moves B by 59 points" in TEX and "38 points at most" in TEX
    assert "moved A by 60 points and B by 8" in TEX and "Sampling costs both models about 8 points" in TEX


def test_figure_data_matches_the_outputs():
    formats = (FIG / "formats.csv").read_text()
    assert "0,B,0.8583,0.0483,0.2700,0.7017" in formats and "2,B-lora,0.4767,0.0467,0.4217,0.3800" in formats
    grid = {name: {tuple(map(int, r.split(",")[:2])): int(r.split(",")[2])
                   for r in (FIG / f"parsers_{name}.csv").read_text().splitlines()[1:]}
            for name in ("a", "b")}
    assert grid["b"][0, 1] == 204 and grid["a"][0, 1] == 366  # normalised passes, exact fails
    assert grid["b"][2, 0] == 162 and grid["b"][3, 1] == 8  # exact not brackets; the eight 'a' items
    assert all(grid[m][i, i] == 0 for m in grid for i in range(4))
