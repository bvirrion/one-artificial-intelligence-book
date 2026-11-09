"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/18-rewards-for-code-and-proofs.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/18-rewards-for-code-and-proofs"

CLAIMS = [
    ("Within twenty updates the reward is above 0.9 on all three seeds", "s04_one_test",
     "seed 3: reward 0.9 reached at update  19"),
    ("by the sixth update half the batch of every seed", "s08_harness", "half the batch at update 6;"),
    ("The reward reaches 0.9 at updates 15, 10 and 19", "s04_one_test", "seed 2: reward 0.9 reached at update  10"),
    ("seeds 2 and 3 end at \\texttt{x0mx+} and \\texttt{xx0m+}", "s04_one_test",
     "greedy program at 200: 'xx0m+' (partial)"),
    ("and of five 714\\,528", "s02_tasks", "           5    714,528"),
    ("Doubling has 127 correct programs of at most five instructions, the absolute value 4", "s02_tasks",
     "dbl   x2*         1.00   127: xx+"),
    ("Doubling has 127 correct programs of at most five instructions, the absolute value 4", "s02_tasks",
     "abs   xx-m        1.00     4: xx-m"),
    ("right on the 11 inputs from 0 to 10", "s02_tasks", "passes 0.52 of 21 inputs: partial"),
    ("sampled programs pass 0.78 to 0.98 of the inputs", "s03_sft", "add    x3+hx  0.78"),
    ("sampled programs pass 0.78 to 0.98 of the inputs", "s03_sft", "x-h0j  0.98"),
    ("sampled programs pass 0.04 to 0.06", "s03_sft", "dbl    xxmh3  0.04         x0mhx  0.06"),
    ("the hidden tests 0.47 to 0.50 of the time", "s05_hidden", "    80   0.95 / 0.95   0.97 / 0.47"),
    ("the hidden tests 0.47 to 0.50 of the time", "s05_hidden", "   200   1.00 / 0.99   1.00 / 0.49   1.00 / 0.50"),
    ("With one test the hidden pass rate is 0.49, 0.50 and 0.99", "s06_more_tests",
     "    1    1.00  0.49 0.50 0.99"),
    ("half the batch is correct from update 9 to 71", "s06_more_tests", "[9, 39, 71]"),
    ("the hidden pass rate 0.98 to 1.00", "s06_more_tests", "    3    1.00  0.98 1.00 1.00"),
    ("between 34 and 71 on the others", "s06_more_tests", "[9, 34, 63]"),
    ("half the batch correct from update 13, 20 and 73", "s07_random",
     "seed 3: hidden pass rate 0.00 -> 1.00; half correct from update 73"),
    ("goes from 0.00 or 0.02 to 1.00", "s07_random", "seed 2: hidden pass rate 0.02 -> 1.00"),
    ("take half the batch by updates 6, 5 and 4", "s08_harness",
     "seed 3: programs that stop take half the batch at update 4; reward 1.00, hidden 0.00"),
    ("leave five values on the stack or pop an empty one", "s08_harness", "Error(reason='5 values left')"),
    ("the empty program, the halt, the crash and the endless loop", "s09_mutants",
     "v1: FAILS the check; known-bad programs scored 1.0: ['', 'h', 'x+', '1j']"),
    ("Of the 192 goals one swap away, 32 are held out", "s10_proofs", "goals 1 swap(s) away: 160 for training, 32"),
    ("proofs rise from 0.59 and 0.37 to 0.99 and 0.86", "s11_proof_rl", "   2     200    0.86   0.00    0.86"),
    ("proofs rise from 0.59 and 0.37 to 0.99 and 0.86", "s11_proof_rl", "   1       0    0.63   0.09    0.59"),
    ("the admit share is 0.80 by update 50 and 0.99 by 200", "s11_proof_rl", "   3      50    0.93   0.80    0.13"),
    ("The share that checks is 0.99, 0.86 and 0.98", "s11_proof_rl", "   3     200    0.98   0.99    0.00"),
    ("which proves 0.01 to 0.21 of held-out goals", "s12_admit", "weak      before RL: proved 0.01 0.02 0.21"),
    ("at 0.8 the admit share is 0.35", "s12_admit", "weak         0.8     0.57    0.27     0.01   0.35    0.56"),
    ("which proves 0.65 to 0.75", "s12_admit", "stronger  before RL: proved 0.65 0.70 0.75"),
    ("a free admit keeps 0.07 to 0.38 of the replies", "s12_admit",
     "stronger     0.0     0.98    0.80     0.07   0.17    0.38"),
    ("at a charge of 0.5 two seeds of three admitted everything", "s12_admit",
     "weak         0.5     1.00    0.00     0.46   1.00    1.00"),
    ("rises under RL above 0.95", "s12_admit", "stronger     0.2     0.96    0.96"),
    ("the weak start's real proofs rise from 0.02 to 0.27", "s12_admit",
     "weak         1.0     0.27    0.27     0.00   0.00    0.00"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    hidden = _rows("hidden")
    assert len(hidden) == 21 and hidden[-1]["hidden1"] == "0.5000" and hidden[-1]["hidden2"] == "1.0000"
    kinds = _rows("kinds")
    assert kinds[0]["v1_stops"] == "0.6172" and kinds[1]["v1_stops"] == "0.9703" and kinds[-1]["fixed_correct"] == "0.9953"
    admit = {r["charge"]: r for r in _rows("admit")}
    assert admit["0.8"]["weak"] == "0.3524" and admit["0.0"]["strong_hi"] == "0.3825"
    assert "0.62 of the batch in the first ten updates and 0.97 in the next ten" in TEX
