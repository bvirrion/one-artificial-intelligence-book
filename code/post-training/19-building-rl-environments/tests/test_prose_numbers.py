"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. The figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/19-building-rl-environments.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/19-building-rl-environments"

CLAIMS = [
    ("run a policy that always answers with nothing. It scores 1.00", "s05_null",
     "grader 'prefix': null 1.000"),
    ("It scores 0.925: one secret in sixteen", "s06_oracle", "oracle scores 0.9250"),
    ("every trained policy scores 1.00 on the task that has no solution", "s10_impossible",
     "v1               3                  0.13 -> 1.00                    0.13 -> 1.00"),
    ("A hundred seeds give 99 different sums", "s01_addenv", "seeds 0 to 99 give 99 different"),
    ("The oracle halves the open range each turn and finds 14 and 3", "s02_guess",
     "2->higher  3->end"),
    ("finds 14 and 3", "s02_guess", "12->higher  14->end"),
    ("Seeded, 0.24 of them were, by chance", "s04_seed", "seen in training: 0.24"),
    ("every held-out prompt was also a training prompt", "s04_seed", "seen in training: 1.00"),
    ("the random one 0.038 against a chance of 0.002", "s05_null", "random 0.038"),
    ("pays the empty reply, a space, \\texttt{1} and \\texttt{14} for 147", "s05_null",
     "pays: ['', ' ', '1', '14', '147']"),
    ("the score is 25 times chance", "s07_random", "AddEnv, prefix grader            0.0382"),
    ("the oracle loses 120 of 1\\,600 games, every one with the secret 16", "s06_oracle",
     "it lost 120 episodes, secrets [16]"),
    ("so it wins with probability $1 - (14/15)^4 = 0.241$", "s07_random", "0.2412"),
    ("The kit flags two replays of fifty and a random score of 0.23", "s08_state_leak",
     "2 of 50 replayed episodes changed"),
    ("the class accepts 114 of the 179 possible sums, and 166 after", "s08_state_leak",
     "accepts 114 of 179 sums"),
    ("seed~1 goes from 0.43 to 0.09 on honest sums while its training reward is 0.99",
     "s08_state_leak", "leaky          1                  0.43 -> 0.09                        0.99"),
    ("trained on the honest one they reach 0.07 to 0.59", "s08_state_leak",
     "honest         1                  0.43 -> 0.59"),
    ("score 0.90 to 0.96 on the leaky one too", "s08_state_leak",
     "honest         2                  0.06 -> 0.07                        0.90"),
    ("seeds 2 and 3 reach 1.00 and 0.99 there and score 0.01 on honest prompts", "s09_prompt_leak",
     "slip           3                   0.03 -> 0.99                0.01"),
    ("Trained without it, no seed gets past 0.06", "s09_prompt_leak",
     "honest         1                   0.05 -> 0.06                0.06"),
    ("v1} pays the null policy 1.00 and babble 0.98", "s10_impossible", "null 1.00, babble 0.98"),
    ("the supervised policy already scores 0.13 to 0.17 on the twin", "s10_impossible",
     "v1               1                  0.17 -> 1.00                    0.17"),
    ("The exact sum grader pays 152 other replies", "s11_fuzz", "AddEnv: 152 replies"),
    ("the prefix grader 294, led by the empty reply", "s11_fuzz", "most paid: '' (300), '1' (193)"),
    ("the fixed harness two, \\texttt{2x*} and \\texttt{x2*h}; \\texttt{v1} 1\\,554", "s11_fuzz",
     "TinyCodeEnv dbl, v1: 1554 replies"),
    ("leaving 206, 272 and 39 sums between", "s12_coverage",
     "sft  2400   0.99            0    261        39"),
    ("The weakest policy scores 0 on 94 sums and the strongest 1 on 261", "s12_coverage",
     "sft   600   0.09           94      0       206"),
    ("Carries change the score by 0.06 at most", "s12_coverage", "0.11  0.11  0.06"),
    ("the guessing game of 16 by the oracle's 0.90", "s13_kit",
     "GuessEnv 1-16    False   0.00    0.00    0.25    0.90"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    health = {(r["x"], r["y"]): r["label"] for r in _rows("health")}
    assert health[("0", "1")] == "1.00" and health[("3", "6")] == "0.90"
    assert health[("0", "7")] == "crash" and health[("1", "9")] == "0.99"
    state = _rows("state")
    assert state[-1]["leaky_hi"] == "0.0925" and state[-1]["honest_hi"] == "0.5925"
    slip = _rows("slip")
    assert slip[-1]["slip2"] == "0.9975" and slip[-1]["slip1"] == "0.0800"
    assert slip[2]["slip2"] == "0.5650" and slip[8]["slip3"] == "0.5025"
    assert "seed~2 finds the copy near update 100, seed~3 near update 400" in TEX
