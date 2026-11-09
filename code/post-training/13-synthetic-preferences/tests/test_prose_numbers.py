"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/13-synthetic-preferences.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/13-synthetic-preferences"

CLAIMS = [
    ("The writer scores 0.41 on the suite", "s01_write", "suite score of the writer: 0.41"),
    ("\\texttt{redein} and \\texttt{reasives}", "s01_write", "'Repeat: redein'"),
    ("Right 0.371, wrong 0.508, malformed 0.122", "s02_census", "right 0.371   wrong 0.508   malformed 0.122"),
    ("The 3\\,000 prompts hold 2\\,005 distinct ones; \\texttt{Larger: 7 or 5} was written 16 times", "s02_census",
     "'Larger: 7 or 5'          16 times"),
    ("The rule filter keeps 1\\,663 of the 3\\,000: right 0.338, wrong 0.658, malformed 0.004", "s03_filter",
     "the rule filter keeps 1663: right 0.338   wrong 0.658   malformed 0.004"),
    ("The seed-only model scores 0.10 to 0.14", "s04_round", "   1       0.14                 0.96   0.97      26"),
    ("26 to 28 new tasks join the pool, right on 0.11 to 0.19 of them", "s04_round",
     "   3       0.10                 0.95   0.97      28          0.11             0.10"),
    ("The pool grows from 50 to 562 at the median", "s05_rounds", "    5   562  0.14  0.12  0.10"),
    ("right on 0.07 to 0.18 of tasks at the median", "s05_rounds", "    1    78  0.12  0.11  0.10            49          0.18"),
    ("The suite score falls from 0.41 to 0.36, 0.31, 0.27, 0.24 and 0.24 at the median", "s06_collapse",
     "  4  0.22  0.24  0.28        0.24"),
    ("Compare tasks fall from 0.121 of what seed~1's generation~0 wrote to 0.019 of generation~4's", "s06_collapse",
     "  gen 4               0.112   0.058   0.016   0.329   0.132   0.019"),
    ("last-word tasks from 0.077 to 0.016; plural tasks, which no generation can answer, rise from 0.243 to 0.329",
     "s06_collapse", "  gen 0               0.145   0.142   0.077   0.243   0.151   0.121"),
    ("the suite score 0.41 to 0.24, the data right 0.371 to 0.232 by way of 0.191", "s07_signals",
     "  3         0.27  0.191       0.462               3.238          0.099"),
    ("duplicates 0.332 to 0.459, first-word entropy 2.654 to 3.246 bits, character distance 0.040 to 0.092",
     "s07_signals", "  4         0.24  0.232       0.459               3.246          0.092"),
    ("duplicates 0.332 to 0.459, first-word entropy 2.654 to 3.246 bits, character distance 0.040 to 0.092",
     "s07_signals", "  0         0.41  0.371       0.332               2.654          0.040"),
    ("rises from 0.674 to 0.800, 0.854, 0.868 and 0.868, and of its own prompts from 0.349 to 0.395", "s08_self",
     "  0                    0.674    0.349  |               0.371"),
    ("rises from 0.674 to 0.800, 0.854, 0.868 and 0.868, and of its own prompts from 0.349 to 0.395", "s08_self",
     "  4                    0.868    0.395  |               0.232"),
    ("the generations score 0.53, 0.70, 0.83, 0.86, 0.91 and 0.94", "s09_own_eval",
     "  5                    0.94                0.39        0.24"),
    ("Thirty items, 1\\,\\% of 3\\,000, catch a 5-point drop on 0.10 of audits, barely above the 0.05 false alarms",
     "s10_audit", "                  30            1.0%                      0.10                  0.046"),
    ("1\\,000 catch 0.76, 2\\,000 catch 0.96. The normal formula asks 1\\,118 items", "s10_audit",
     "items for 80 % power, by the normal formula: 1118"),
    ("0.24 with no filter (0.22 to 0.25), 0.28 with the rule filter (0.17 to 0.28)", "s11_mix",
     "  0%  rule    0.41 (0.41-0.42)  0.33 (0.33-0.36)  0.29 (0.22-0.32)  0.28 (0.17-0.28)"),
    ("0.32 with 10\\,\\% real tasks (0.29 to 0.33), 0.36 with 50\\,\\% (0.36 to 0.36)", "s11_mix",
     " 50%  all     0.41 (0.41-0.42)  0.37 (0.37-0.39)  0.37 (0.35-0.38)  0.36 (0.36-0.36)"),
    ("ranking by source is right on 0.819 to 0.868 of pairs", "s12_pairs",
     "source          1          0.79        0.17         0.819        0.704            0.43"),
    ("against 0.920 to 0.974 and 0.85 to 0.94", "s12_pairs",
     "rater           2          0.80        0.16         1.000        0.974            0.94"),
    ("picks replies worth 0.43 and 0.60, below the 0.61 and 0.62", "s12_pairs",
     "source          2          0.80        0.16         0.835        0.744            0.60"),
    ("compare tasks are 0.154 of what joins in round~0, falling to 0.051 by round~4", "s13_hole",
     "      0                 0.154           0.44                    0.03"),
    ("the compare score stays between 0.02 and 0.14", "s13_hole",
     "      1                 0.000           0.14                    0.02"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    mix = _rows("mix")
    assert mix[5]["r0_mid"] == "0.2400" and mix[5]["rule_lo"] == "0.1700" and mix[5]["r50_mid"] == "0.3633"
    signals = _rows("signals")
    assert signals[1]["char_tv"] == "1.6930" and signals[4]["score"] == "0.5806"


def test_derived_numbers():
    assert round(0.371 / (1 - 0.122), 2) == 0.42 and "below the 0.42 of all well-formed tasks" in TEX
    assert round(0.068 / 0.040 - 1, 1) == 0.7 and round(1 - 0.36 / 0.41, 2) == 0.12
    assert round((0.35 * 0.65 / 30) ** 0.5, 3) == 0.087 and "it is 0.087" in TEX
    assert round(0.41 - 0.32, 2) == 0.09 and round(0.41 - 0.36, 2) == 0.05
    assert "a tenth of the data real gives up 0.09 of the 0.41 over five generations, half gives up 0.05" in TEX
    assert round(0.942 - 0.832, 1) == 0.1 and round(1 - 0.24 / 0.41, 1) == 0.4
