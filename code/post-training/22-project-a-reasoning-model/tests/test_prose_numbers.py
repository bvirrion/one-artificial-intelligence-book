"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. The figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/22-project-a-reasoning-model.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/22-project-a-reasoning-model"

CLAIMS = [
    ("its sampled score on held-out sums goes from a median of 0.50 to 0.87", "s05_loop",
     "update   0: sampled 0.41 0.50 0.54"),
    ("from 0.53 to 0.94, on three seeds", "s05_loop", "worked share 0.93 0.94 0.97"),
    ("The merged token makes those prompts one id shorter", "s02_tokens", "spaced 12 ids"),
    ("`` 1'' is one token, id 495", "s02_tokens", "' 1': [495]"),
    ("The worked reply is nineteen ids", "s02_tokens", "reply  19 ids"),
    ("its run ends where it started, at 0.41", "s10_mutants",
     "all-pass grader        0.41  0.41  0.41  0.41"),
    ("Shuffled rewards fail worse than doing nothing, at 0.21", "s10_mutants",
     "shuffled rewards       0.41  0.20  0.20  0.21"),
    ("It ends at a sampled score of 0.83", "s01_acceptance",
     "sampled score, 2 digits                   0.83"),
    ("Its share, 0.86, misses its bar by 0.04", "s01_acceptance",
     "worked share, 2 digits                    0.86  needs >= 0.90  FAIL"),
    ("ValueError: expected sequence of length 13 at dim 1 (got 12)", "s03_spaces",
     "ValueError: expected sequence of length 13 at dim 1 (got 12)"),
    ("by 0.14 at 1", "s03_spaces", "spaced: 1 0.46"),
    ("The loss falls from 2.07 in the first hundred steps to about 0.2 by step 900", "s04_seed",
     "seed 1: SFT loss by 300 steps 2.07 0.43 0.25 0.20"),
    ("0.64 to 0.77 of held-out sums when it decodes greedily and on 0.41 to 0.54", "s05_loop",
     "greedy 0.64 0.74 0.77"),
    ("By update 50 the sampled score is 0.71 to 0.73 and by update 150 0.86 to 0.89", "s05_loop",
     "update  50: sampled 0.71 0.72 0.73"),
    ("greedy is at 0.97 to 0.99", "s05_loop", "update 150: sampled 0.86 0.87 0.89, greedy 0.97 0.99"),
    ("The reply grows from 9.7 ids to 15.5", "s06_log", "   150     0.86    0.99   0.93    15.5"),
    ("rises from 0.10 to between 0.30 and 0.46", "s06_log", "0.46       4.0"),
    ("passes the run of seed~1 at update 70, where the sampled score is 0.78", "s06_log",
     "a greedy-only bar of 0.95 passes at update 70, where the sampled score is 0.78"),
    ("about 14 minutes", "s07_three", "3 digits, 2,000 SFT steps, 200 updates"),
    ("0.21 to 0.39 sampled, and end higher, at 0.93 on all three seeds", "s07_three",
     "update 200: sampled 0.93 0.93 0.93"),
    ("with the worked share at 0.99 or 1.00", "s07_three", "worked share 0.99 1.00 1.00"),
    ("right on 0.39 of its replies against 0.45 for direct ones", "s08_replies",
     "update 0: worked 106/200, right 0.39; direct 94/200, right 0.45"),
    ("the worked replies are right 0.74 of the time and the direct ones 0.52", "s08_replies",
     "update 20: worked 118/200, right 0.74; direct 82/200, right 0.52"),
    ("0.80 against 0.53 at update 50, 0.88 against 0.60 at 150", "s08_replies",
     "update 150: worked 185/200, right 0.88; direct 15/200, right 0.60"),
    ("84+17=4+7=11;\\allowbreak 8+1+1=9;\\allowbreak 91", "s08_replies", "84+17=4+7=11;8+1+1=9;91"),
    ("97+33=7+3=10;\\allowbreak 9+3+1=14;\\allowbreak 140", "s08_replies",
     "97+33=7+3=10;9+3+1=14;140"),
    ("On the running project the constant is 0.60 per ten updates", "s09_replicator",
     "c = 0.60 per ten updates"),
    ("within 0.03 to 0.08 at every point", "s09_replicator", "largest error 0.03"),
    ("within 0.13 to 0.21", "s09_replicator", "3 digits, seed 3: share 0.38 at 0; at the end"
     " predicted 1.00, measured 1.00; largest error 0.21"),
    ("only 0.36 of them all equal", "s10_mutants", "0.60    0.23      0.36"),
    ("a fall from 0.78 to 0.46 between updates 70 and 80", "s10_mutants",
     "resume from the seed   0.41  0.78  0.46  0.83"),
    ("its training reward averages 0.82, higher than the project's 0.74", "s10_mutants",
     "loose grader           0.41  0.74  0.74  0.78           0.95    0.82"),
    ("Random weights start with a higher loss, 2.90 against 2.07", "s11_random",
     "random weights: SFT loss, first 100 steps 2.88 2.90 2.90, last 100 0.17 0.21 0.22"),
    ("they end at 0.89 to 0.93 against 0.86 to 0.89", "s11_random",
     "update 150: sampled 0.89 0.91 0.93"),
    ("their seed scores the same, 0.40 to 0.54 sampled", "s11_random",
     "update   0: sampled 0.40 0.51 0.54"),
    ("its seed is right on 0.88 to 0.91 of sampled replies against 0.78 to 0.82", "s11_random",
     "update   0: sampled 0.78 0.79 0.82"),
    ("BASE ends at 0.91 to 0.97 and random weights at 0.95 to 0.98", "s11_random",
     "update 150: sampled 0.95 0.96 0.98"),
    ("a model of 105\\,728 parameters over 14 ids", "s12_pocket", "POCKET 105,728 parameters, 14 ids"),
    ("it ends at 0.97 to 0.98", "s12_pocket", "POCKET, chapter 16 update 150: sampled 0.97 0.98 0.98"),
    ("subtraction, the same sums with spaces", "s13_cannot", "subtraction  right 0.00"),
    ("writes the columns of \\texttt{75+70} and its wrong sum, 145", "s13_cannot",
     "75-70= -> 5+0=5;7+7=14;145"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_spaced_drop_at_1_and_on_average():
    lines = (OUT / "s03_spaces.txt").read_text(encoding="utf8").splitlines()
    plain, spaced = ([float(x) for x in re.findall(r"\d\.\d\d", line)] for line in lines[-2:])
    assert round(plain[0] - spaced[0], 2) == 0.14
    assert round(sum(plain) / 9 - sum(spaced) / 9, 2) == 0.12
    assert sum(s < p for p, s in zip(plain, spaced, strict=True)) == 8


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    two, three = _rows("curves_2"), _rows("curves_3")
    assert f"{float(two[-1]['sampled']):.2f}" == "0.87" and two[-1]["update"] == "150"
    assert f"{float(three[-1]['sampled']):.2f}" == "0.93" and three[-1]["update"] == "200"
    assert f"{float(two[0]['length']):.1f}" == "9.7" or float(two[0]["length_lo"]) <= 9.7
    starts = {(r["start"], r["update"]): float(r["sampled"]) for r in _rows("starts")}
    assert f"{starts['POCKET', '150']:.2f}" == "0.98" and f"{starts['random', '150']:.2f}" == "0.91"
    assert f"{starts['BASE long', '0']:.2f}" in ("0.89", "0.90")
