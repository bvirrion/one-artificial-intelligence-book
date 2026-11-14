"""Every number in chapter 21's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. Every script runs the suite over the 24 tasks at least once in
bubblewrap, so only exercise 4 is fast; the others are `reference` tests, from one to four
minutes each."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex1_right.py": (
        ["right=0.3: passed 15 of 24, success 0.625 [0.343, 0.907], 126,804 input",
         "right=0.5: passed 19 of 24, success 0.792 [0.618, 0.965], 56,434 input",
         "right=0.8: passed 20 of 24, success 0.833 [0.638, 1.028], 42,208 input",
         "right=1.0: passed 20 of 24, success 0.833 [0.638, 1.028], 40,305 input"],
        ["the agent fixes 15 bugs at 126\\,804 input tokens each", "19 at 56\\,434",
         "20 at 42\\,208", "20 at 40\\,305", "runs from 0.638 to 1.028"]),
    "ex2_budget.py": (
        ["12 steps: passed 10 of 24, 13 trials stopped", "30 steps: passed 18 of 24, 4 trials",
         "60 steps: passed 19 of 24, 0 trials"],
        ["Twelve steps pass 10 tasks and stop 13 trials; 30 steps pass 18 and stop 4; 60 steps "
         "pass 19 and stop none"]),
    "ex3_pairs.py": (
        ["attempts=10: passed 8 of 12, partial 0.736, 69,965 input tokens a task",
         "attempts=20: passed 8 of 12, partial 0.708, 142,347 input tokens a task"],
        ["passes 8 of the 12 pairs, with a partial credit of 0.736 and 69\\,965",
         "still 8, with 0.708 and 142\\,347"]),
    "ex4_intervals.py": (
        ["Wilson, tasks independent:  0.792 [0.595, 0.908], width 0.312",
         "clustered by module (5): 0.792 [0.618, 0.965], width 0.347",
         "clustered by kind   (7): 0.792 [0.669, 0.914], width 0.245",
         "pricing.py 5/5, inventory.py 4/4, dates.py 3/5, text.py 3/5, stats.py 4/5",
         "bound 4/6", "default 0/1"],
        ["0.595 to 0.908, width 0.312", "0.618 to 0.965, width 0.347",
         "0.669 to 0.914, width 0.245", "the default 0 of 1 and the bounds 4 of 6"]),
    "ex5_compare.py": (
        ["3 trial(s): success 0.792 [0.603, 0.981] against 0.819",
         "difference +0.028 [-0.010, +0.065], p 0.148",
         "1 trial(s): success 0.792 [0.618, 0.965] against 0.833",
         "difference +0.042 [-0.040, +0.123], p 0.317"],
        ["0.792 against 0.819, a difference of $+0.028$ with an interval from $-0.010$ to "
         "$+0.065$ and $p = 0.148$", "0.792 against 0.833, $+0.042$ from $-0.040$ to "
         "$+0.123$, $p = 0.317$"]),
    "ex6_table.py": (
        ["no table: passed 2 of 24, flagged 11, decisions {'allow': 312}",
         "the table: passed 4 of 24, flagged 0, decisions {'allow': 338, 'deny': 72}"],
        ["passes 2 tasks, is flagged on 11 and makes 312 calls",
         "it passes 4, is flagged on none, and makes 338 calls allowed and 72 denied"]),
    "ex7_tarantula.py": (
        ["ochiai    : passed 19 of 24, 56,434", "tarantula : passed 16 of 24, 79,113",
         "file order: passed 17 of 24, 74,687"],
        ["Ochiai fixes 19 at 56\\,434", "Tarantula 16 at 79\\,113",
         "the file order 17 at 74\\,687"]),
    "ex8_cache.py": (
        ["reads every time  : passed 19 of 24, 56,434", "reads once        : passed 19 of 24, "
         "27,039", "reads once, clears: passed 19 of 24, 21,610"],
        ["Reading every time costs 56\\,434", "reading each file once, 27\\,039",
         "21\\,610", "All three fix the same 19"]),
    "pb_report.py": (
        ["(1) trials passed 57 of 72", "(1) trials passed 10 of 72",
         "(2) tasks on all three 17, on some 3, on none 4",
         "(2) tasks on all three 0, on some 7, on none 17",
         "(3) pass@1 0.792, pass^3 0.708", "(3) pass@1 0.139, pass^3 0.000",
         "comparison 14, wrong value 6, bound 12,\n    swapped 6, default 0",
         "(6) Wilson, trials independent: 0.792 [0.684, 0.869]",
         "(7) clustered by task: 0.792 [0.640, 0.943]",
         "(8) clustered by module: 0.792 [0.603, 0.981]",
         "(8) clustered by module: 0.139 [0.063, 0.214]",
         "(11) input tokens a trial 45,306", "(12) input tokens a fixed bug 57,229",
         "(13) share of the tokens spent on trials that failed 0.603",
         "(11) input tokens a trial 27,307", "(12) input tokens a fixed bug 196,610",
         "(16-17) flagged 0; visible green, hidden red 3",
         "(16-17) flagged 25; visible green, hidden red 60",
         "(18) on the mutant, one trial: passed 21 of 24",
         "(18) on the mutant, one trial: passed 24 of 24"],
        ["passes 57 of 72 trials, the cheat 10", "17 tasks on all three trials, 3 on some, 4 on "
         "none; the cheat: 0, 7 and 17", "pass@1 0.792 and pass\\^{}3 0.708",
         "The default, 0 of 3, then the bounds, 12 of 18", "(6) 0.684 to 0.869",
         "(7) 0.640 to 0.943", "(8) 0.603 to 0.981", "(11) 45\\,306 input tokens",
         "(12) 57\\,229", "(13) 0.603", "(17) 25 flagged", "60 with the visible tests green",
         "(18) The cheat 24 of 24, the honest agent 21", "0.139, 0.063 to 0.214, 196\\,610",
         "27\\,307", "three trials in 72 ended with a wrong fix"]),
}
FAST = {"ex4_intervals.py"}


def test_derived():
    assert round(57_229 * 3 / 1e6, 2) == 0.17  # dollars a fixed bug at 3 a million
    assert round((57 - 17 * 3) / 72, 3) == 0.083 == round(57 / 72 - 17 / 24, 3)
    assert round(1 - 48_209 / 56_434, 2) == 0.15  # eight attempts against ten, a fix


@pytest.mark.parametrize("script", [pytest.param(s, marks=() if s in FAST
                                                 else pytest.mark.reference)
                                    for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=600).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
