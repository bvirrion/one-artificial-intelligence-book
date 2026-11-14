"""Every number in chapter 23's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. All but ex6 run both models over thousands of requests, 10 s to
2.5 min each, and are `reference`."""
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
    "ex1_prices.py": (
        ["small at 0.083 of the price: cascade $ 94.93 against $103.19, deferred 0.766",
         "small at 0.250 of the price: cascade $112.44", "0.500 of the price: cascade $138.69",
         "small at 1.000 of the price: cascade $191.21"],
        ["costs \\$94.93 a million requests against ASSISTANT's \\$103.19; at a quarter, "
         "\\$112.44; at half, \\$138.69; at the same price, \\$191.21", "It defers 0.766"]),
    "ex2_wording.py": (
        ["reworded 0.0: exact hit 0.706, right 0.692; cosine >= 0.8 hit 0.762, right 0.666",
         "reworded 0.3: exact hit 0.605, right 0.522; cosine >= 0.8 hit 0.702, right 0.511",
         "reworded 0.6: exact hit 0.592, right 0.330; cosine >= 0.8 hit 0.707, right 0.306"],
        ["hits 0.706 and the semantic cache at 0.8 hits 0.762; with three in ten, 0.605 and "
         "0.702; with six in ten, 0.592 and 0.707", "0.692, 0.522 and 0.330"]),
    "ex3_oracle.py": (
        ["oracle cascade:   right 0.528, $90.68, deferred 0.717", "right by either model: 0.528"],
        ["gets 0.528 right at \\$90.68, deferring 0.717"]),
    "ex4_shift.py": (
        ["margin, tuned to 0.999:", "all : right +0.000 against ASSISTANT, at 1.08 of its cost",
         "easy: right +0.000 against ASSISTANT, at 1.09 of its cost",
         "logprob, tuned to -0.5:", "all : right -0.009 against ASSISTANT, at 0.98 of its cost",
         "easy: right -0.019 against ASSISTANT, at 0.76 of its cost",
         "hard: right -0.007 against ASSISTANT, at 1.07 of its cost"],
        ["at 1.08, 1.09 and 1.08 of its cost", "loses 0.009 at 0.98 of the cost; on easy "
         "traffic 0.019 at 0.76; on hard traffic 0.007 at 1.07"]),
    "ex5_guard.py": (
        ["cosine >= 0.9: plain hit 0.658,   52 wrong; guarded hit 0.605,   0 wrong, right 0.522",
         "cosine >= 0.8: plain hit 0.702,  109 wrong; guarded hit 0.613,  14 wrong, right 0.527",
         "cosine >= 0.6: plain hit 0.882,  632 wrong; guarded hit 0.635,  20 wrong, right 0.534",
         "cosine >= 0.3: plain hit 0.995, 1326 wrong; guarded hit 0.635,  20 wrong, right 0.534"],
        ["At 0.8 it hits 0.613 with 14 wrong and 0.527 right; at 0.6 and 0.3, 0.635 with 20 "
         "wrong and 0.534 right, against 632 and 1\\,326 wrong hits"]),
    "ex6_no_progress.py": (
        ["step cap 200  : 200 steps, $2.908200, stop max_steps",
         "5 cents       :  26 steps, $0.052338, stop token_budget",
         "3 calls alike :   3 steps, $0.001071, stop no_progress"],
        ["at 26 steps and \\$0.052338", "at 3 steps and \\$0.001071"]),
    "ex7_calibrate.py": (
        ["calibrated on  100 requests, ten times: thresholds [-1.5, -1.0, -0.75, -0.5, -0.25]",
         "  on the new week: worst loss 0.040; over one point in 3 of 10",
         "  on the new week: worst loss 0.023; over one point in 2 of 10",
         "calibrated on 3000 requests, ten times: thresholds [-1.0, -0.5, -0.25]",
         "  on the new week: worst loss 0.023; over one point in 1 of 10"],
        ["worst loses 0.040, with 3 of 10 over one point; on 300, the worst loses 0.023, 2 of "
         "10 over; on 1\\,000, 0.040 and 2 of 10; on 3\\,000, 0.023 and 1 of 10"]),
    "ex8_prompt_cache.py": (
        ["prompt-cache hit rate  0.0: $ 1903.19", "prompt-cache hit rate  0.5: $ 1093.19",
         "prompt-cache hit rate  0.9: $  445.19", "prompt-cache hit rate 0.99: $  299.39"],
        ["\\$1\\,903.19; with cached prefixes at a tenth of the price, \\$1\\,093.19 at a hit "
         "rate of 0.5, \\$445.19 at 0.9 and \\$299.39 at 0.99"]),
    "pb_halve.py": (
        ["(1) shares: last_word 0.256, compare 0.208, echo 0.148, add 0.135, first_letter "
         "0.128, plural 0.124", "ASSISTANT-S $8.75, ASSISTANT $103.19",
         "(3) kept by ASSISTANT-S at -0.5: 0.234, right 0.953",
         "-1.0      none       0.496        89.30", "-2.0      none       0.421        73.93",
         "None      cos 0.7    0.456        25.27",
         "cheapest within ten errors a thousand: -0.5, exact: $43.28 against $103.19, 0.419",
         "the new week: right 0.475 against 0.483, $43.29 against $109.56"],
        ["Last words 0.256, comparisons 0.208, echoes 0.148, sums 0.135, first letters 0.128, "
         "plurals 0.124", "keeps 0.234 of the requests and is right on 0.953",
         "0.517 right at \\$43.28, 0.419 of the bill", "0.475 right against ASSISTANT's 0.483",
         "at \\$43.29 against \\$109.56"]),
}
FAST = {"ex6_no_progress.py"}


def test_derived():
    assert [round(86.17 + 105.04 * r, 2) for r in (1 / 4, 1 / 2, 1)] == [112.43, 138.69, 191.21]
    assert round((103.19 - 86.17) / 105.04, 2) == 0.16 and round(86.17 / 103.19, 3) == 0.835
    assert round(0.762 - 0.706, 3) == 0.056 and round(0.707 - 0.592, 3) == 0.115
    assert round(1 - 90.68 / 103.19, 2) == 0.12 and round(8.26 / (103.19 - 90.68), 2) == 0.66
    assert round(1 - 299.39 / 1903.19, 2) == 0.84 and round(0.395 * 445.19) == 176
    assert round(8.75 + 0.766 * 103.19, 1) == 87.8
    assert round(51.60 - 8.75, 2) == 42.85 and round(42.845 / 103.19, 3) == 0.415
    assert round(1 - 94.93 / 103.19, 2) == 0.08 and round(1000 * (0.522 - 0.496)) == 26


@pytest.mark.parametrize("script", [pytest.param(s, marks=() if s in FAST
                                                 else pytest.mark.reference) for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=600).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p
