"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/06-speculative-decoding.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/06-speculative-decoding"

CLAIMS = [
    ("Thirty-two tokens for 16 target calls", "s02_greedy_spec", "32 tokens in 16 target calls: 2.00 tokens per call"),
    ("the same 32 tokens as plain greedy decoding for all eight prompts at every $k$", "s03_same_output",
     " 6  8/8 prompts     2.19"),
    ("Not one prompt matches, tokens per call fall to about one", "s04_cache_rollback", " 2  0/8 prompts     1.07"),
    ("96 fail inside the draft, whose block holds 64", "s05_long_answer",
     "96 tokens: ValueError: 64 cached + 1 new tokens > block size 64"),
    ("The first guess is kept 51 to 53\\,\\% of the time", "s06_stats", " 1        0.53"),
    ("the second is kept 69 to 73\\,\\% of the time", "s06_stats", "0.51 0.73 0.64 0.48 0.55 0.33"),
    ("the second is kept 69 to 73\\,\\% of the time", "s06_stats", " 2        0.43                    1.85          819  0.51 0.69"),
    ("a round of 4 adds 2.19 tokens, a round of 6 only 2.31", "s06_stats", " 4        0.31                    2.19"),
    ("a round of 4 adds 2.19 tokens, a round of 6 only 2.31", "s06_stats", " 6        0.23                    2.31"),
    ("at $c = 0.45$ the best $k$ is 1 to 3, and the gain at most 1.46", "s10_when_it_pays", "k=3  1.46x"),
    ("the most likely token comes out 55\\,\\% of the time instead of 44", "s11_sampling_wrong",
     "'o'         0.436  0.488        0.548"),
    ("the second falls from 0.350 to 0.276, and the total variation from the target is 0.11", "s11_sampling_wrong",
     "'ite'       0.350  0.046        0.276"),
    ("the second falls from 0.350 to 0.276, and the total variation from the target is 0.11", "s11_sampling_wrong",
     "total variation from the target: 0.114"),
    ("total variation 0.009", "s12_rejection", "total variation from the target: 0.009"),
    ("the correct rule is consistent with the target ($p = 0.43$)", "s13_chi_squared",
     "chi-squared     28.6 on 28 degrees of freedom, p = 0.432"),
    ("1.99 tokens per call against 1.73", "s15_temperature", "          0         2.19             2.02          1.73"
     "              1.99"),
    ("Greedy, the second SMALL gives 2.21 tokens per call against 2.19", "s16_second_draft",
     "SMALL, seed 2       2.9167                            2.21"),
    ("three seeds spread the number over 0.09 for one draft and 0.16 for the other", "s16_second_draft",
     "2.88 2.79 2.87"),
    ("three seeds spread the number over 0.09 for one draft and 0.16 for the other", "s16_second_draft",
     "2.79 2.63 2.69"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert round(sum(0.51**i for i in range(5)), 2) == 1.97
    assert round(171_264 / 942_848, 2) == 0.18
    assert round(2.88 - 2.79, 2) == 0.09 and round(2.79 - 2.63, 2) == 0.16
    assert round(0.4 / 0.05) == 8 and round(0.45 / 0.05) == 9
    assert "With $\\alpha = 0.51$ and independence, a round of 4 would add 1.97 tokens" in TEX


def test_figure_data():
    rows = [line.split(",") for line in (FIG / "next_token.csv").read_text().split()[1:]]
    assert len(rows) == 8 and rows[0][1] == "o" and rows[1][1] == "ite"
    assert abs(float(rows[0][4]) - float(rows[0][2])) < 0.01 < abs(float(rows[0][5]) - float(rows[0][2]))
    speedup = [line.split(",") for line in (FIG / "speedup.csv").read_text().split()[1:]]
    assert speedup[0][1:] == ["1.0000"] * 4 and float(speedup[-1][1]) > float(speedup[-1][4])


def test_measured_structure():
    """The measured steps: shapes and exact columns, never the times."""
    two = (OUT / "s01_two_models.txt").read_text(encoding="utf8")
    assert "942,848 parameters, 4 blocks" in two and "171,264 parameters, 2 blocks" in two and "0.18" in two
    speed = (OUT / "s07_speed.txt").read_text(encoding="utf8")
    assert all(float(x) < 1 for x in re.findall(r"speed-up (\d\.\d+)", speed))  # slower at every k
    flattering = (OUT / "s08_target_only.txt").read_text(encoding="utf8")
    assert all(float(x) > 1 for x in re.findall(r"speed-up (\d\.\d+)", flattering))
    why = (OUT / "s09_why.txt").read_text(encoding="utf8")
    assert [line.split()[4] for line in why.splitlines()[3:]] == ["1.53", "1.85", "2.06", "2.19", "2.31"]
    cheap = (OUT / "s14_ngram_draft.txt").read_text(encoding="utf8")
    assert "acceptance 0.31, 2.19 tokens per call" in cheap and "acceptance 0.39, 1.73 tokens per call" in cheap
    gains = [float(x) for x in re.findall(r"speed-up (\d\.\d+)", cheap)]
    assert gains[0] < 1 < min(gains[1:])
