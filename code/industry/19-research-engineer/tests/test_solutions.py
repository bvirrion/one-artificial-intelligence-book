"""Every number in chapter 19's solutions, checked against the exercise scripts' output. All read
the derived tables or fixed inputs, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_titles.py"), "Researcher, Training                       none",
        "Research Engineer, Tokenization            none", "Research Scientist, RL Safety              post-training",
        "Research Engineer, Systems Safety          infrastructure", "Research Engineer, Evals Infrastructure    evaluation")
    has(run("ex2_margins.py"), "ties: 13 of 133 (10%); margin of one or less: 27 (20%)",
        "post-training       11", "safety               0     1     2     1    16")
    has(SOL, "13 of the 133 postings, 10\\,\\%", "27, 20\\,\\%", "11 of its 63", "16 of its 20")
    has(run("ex3_mts.py"), "title    pretraining 1, post-training 6, evaluation 2, infrastructure 3, safety 1, none 4",
        "text     pretraining 1, post-training 4, evaluation 1, infrastructure 11",
        "chapter  pretraining 1, post-training 6, evaluation 2, infrastructure 7, safety 1",
        "title names a team in 13 of 17; the text agrees on 9")
    has(SOL, "agrees with a named title on 9 of 13", "7 infrastructure and 1 safety")
    has(run("ex4_kappa.py"), "76 postings; observed agreement 0.763; by chance 0.288; kappa 0.67",
        "infrastructure   title   7  text  17", "pretraining      title   8  text   3")
    has(SOL, "0.763", "0.288", "kappa is 0.67", "names 7 times and the text 17", "8 and 3")
    out = run("ex5_distance.py")
    has(out, "post-training: nearest evaluation (0.13)", "pretraining: nearest infrastructure (0.14)",
        "infrastructure        0.14      0.22      0.30      0.00      0.38",
        "pretraining           0.00      0.22      0.37")
    has(SOL, "nearest, 0.13", "infrastructure, 0.14", "farthest apart, 0.38", "evaluation, 0.37")
    has(run("ex6_coverage.py"), "all                  57%      59%           61%",
        "safety               52%      57%           60%", "evaluation           51%      51%           55%",
        "pretraining          77%      77%           77%")
    has(SOL, "from 57\\,\\% to 59\\,\\%", "to 61\\,\\%", "from 52\\,\\% to 57\\,\\% and 60\\,\\%",
        "from 51\\,\\% to 55\\,\\%")
    has(run("ex7_firms.py"), "Anthropic    52       10%       63%", "OpenAI       39        0%       36%        5%       28%       31%",
        "xAI          12       17%       50%        0%       33%", "Cohere       19        5%       32%       16%       37%",
        "Scale AI     11        0%       64%", "pretraining: 8 postings, 5 at Anthropic", "safety: 22 postings, 12 at OpenAI")
    has(run("ex8_duties.py"), "evaluate           44%  highest safety 55%, lowest infrastructure 11%",
        "optimize           43%  highest infrastructure 61%, lowest safety 18%",
        "deploy             35%  highest safety 64%, lowest post-training 29%",
        "debug              32%  highest post-training 32%, lowest safety 0%",
        "run experiments    28%  highest post-training 35%, lowest infrastructure 7%")
    has(SOL, "44 points", "``optimize'', 43", "``deploy'', 35", "``debug'', 32", "``run experiments'', 28")


def test_problem():
    out = run("pb_postings.py")
    has(out, "posting A: team pretraining; scores pretraining 2, infrastructure 2",
        "posting B: team post-training; scores post-training 6, evaluation 1",
        "posting C: team evaluation; scores post-training 1, evaluation 4",
        "1. books 6, 7", "2. books 6, 15", "3. books 7", "4. research method", "6. books 3, 8",
        "per-posting coverage share: A 50%, B 50%, C 88%")
    has(SOL, "A 4 of 8, 50\\,\\%; B 4 of 8, 50\\,\\%; C 7 of 8, 88\\,\\%", "A and B 5 of 8 each, 62.5\\,\\%")
    assert 5 / 8 == 0.625
