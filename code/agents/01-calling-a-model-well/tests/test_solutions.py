"""Every number in chapter 1's solutions that does not depend on the machine, recomputed; the reference tests run
the exercise scripts (they use the cached ASSISTANT) and check what the solutions quote from them."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/01-calling-a-model-well.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    assert round(80 * 3 / 1e6, 5) == 0.00024 and 80 * 3 == 240 and "$80 \\times 3 / 10^6 = 0.00024$" in SOL
    p = 0.03 + 0.005 + 0.002
    assert f"{p**4:.1e}" == "1.9e-06" and round(1000 * p**4, 4) == 0.0019
    assert 125 - 120 == 5 and round(125 / 120 - 1, 2) == 0.04
    assert 657 - 619 == 38 and round(4609 / 431) == 11 and "cuts the refusals by a factor of ten" in SOL
    assert round(1 / (0.020 + 0.0067), 1) == 37.5 and round(1 / 0.0067) == 149 and 10 * 4 == 40


def test_problem_arithmetic():
    n, t, r, p = 50_000, 1.5, 10, 0.03
    assert n / r == 5000 and n * t == 75_000 and round(75_000 / 3600, 1) == 20.8 and 8 * 3600 == 28_800
    assert r * 28_800 == 288_000 and math.ceil(75_000 / 28_800) == 3 and r * t == 15
    assert round(1 / (1 - p), 3) == 1.031 and round(n * p**4, 2) == 0.04 and round(n * p / (1 - p)) == 1546
    assert round(16 / 1.5, 1) == 10.7 and 10 * 3 == 30 and round(0.9 * 1.5 + 0.1 * 4.5, 2) == 1.8
    assert round(50_000 / 9.5) == 5263 and round(5263 / 5000 - 1, 2) == 0.05 and 20 / 2 >= 9.5
    for phrase in ("$50\\,000 / 10 = 5\\,000$\\,s", "$\\lceil 75\\,000 / 28\\,800 \\rceil = 3$",
                   "$50\\,000 \\times 0.03 / 0.97 = 1\\,546$", "$0.9 \\times 1.5 + 0.1 \\times 4.5 = 1.8$\\,s"):
        assert phrase in SOL, phrase


def test_problem_run():  # the stand-in simulation is exact and fast
    out = run("pb_overnight.py")
    for printed in ("3 workers: done 50000, lost 0, refused 1580, end  25083 s,  1.99/s",
                    "15 workers: done 50000, lost 0, refused 1580, end   5020 s,  9.96/s",
                    "16 workers: done 49679, lost 321, refused 11256", "20 workers: done 45927, lost 4073",
                    "30 workers: done 33287, lost 16713", "10.16/s"):
        assert printed in out, printed
    for quoted in ("25\\,083\\,s", "9\\,409\\,s", "5\\,020\\,s", "lose 321 requests after 11\\,256 refusals",
                   "20 lose 4\\,073, 30 lose 16\\,713", "1\\,580"):
        assert quoted in SOL, quoted


def test_exercises_without_the_model():
    out = run("ex3_system_cost.py") + run("ex8_concurrency.py")
    assert "33 words, 80 tokens" in out and "240.000000" in out
    assert "37.5   74.9  149.3  149.3" in out and "W = 40" in out


@pytest.mark.reference
def test_simulations_with_the_model():  # they load the cached ASSISTANT, which CI does not have
    out = run("ex5_wrong_pace.py") + run("ex6_deadline_bound.py") + run("ex7_retry_budget.py")
    for printed in ("60/min: answered 1000, lost 0, refused 0, last answer 940 s", "last answer 485 s",
                    "125/min: answered 960, lost 40, refused 740", "130/min: answered 923, lost 77",
                    "150/min: answered 801, lost 199", "deadline 6    : failed  18", "max    10.5 s",
                    "max    16.0 s", "max    17.4 s", "failed  34", "max    16.3 s",
                    "budget 10%, 10 retries: answered 619, lost 381, refused 431",
                    "budget 50%, 10 retries: answered 620, lost 380, refused 770",
                    "no budget, 10 retries: answered 657, lost 343, refused 4609"):
        assert printed in out, printed


@pytest.mark.reference
def test_exercises_with_the_model():
    out = run("ex1_temperature.py") + run("ex2_max_tokens.py") + run("ex4_client.py")
    for printed in ("T=0.0: score 0.808, different replies per task 1.00, tasks with a right reply in 5: 97/120",
                    "T=0.5: score 0.793, different replies per task 1.48, tasks with a right reply in 5: 107/120",
                    "T=1.5: score 0.517", "3.07", "max_tokens 1: right 122, cut 300, cut but graded right 122",
                    "max_tokens 7: right 258, cut 2, cut but graded right 1", "max_tokens 8: right 258, cut 0",
                    "answered 1000, lost 0, attempts 1048, retries 48", "{408: 1, 429: 44, 500: 3}",
                    "waited 45.0 s; simulated time 77 s"):
        assert printed in out, printed


@pytest.mark.reference
def test_measured_numbers_quoted():
    """The solution of exercise 8 quotes the captured s12; recapturing it means rereading that solution."""
    s12 = (HERE / "outputs" / "s12_batch.txt").read_text()
    rates = [float(x) for x in re.findall(r"([\d.]+) a second", s12)]
    assert round(rates[0]) == 37 and round(rates[1]) == 68 and round(rates[2]) == 131 and 175 <= rates[3] <= 185
    assert "about 37 and 68" in SOL and "four threads measured about 131 and eight about 180" in SOL
