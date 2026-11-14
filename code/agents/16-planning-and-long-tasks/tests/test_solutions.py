"""Every number in chapter 16's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. All are exact on seeded worlds."""
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True, timeout=170).stdout


def check(out, lines, phrases):
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_ex1_ex2_ex3():
    check(run("ex1_rates.py"),
          ["p   0.9: right 0.012, p^41 0.013", "p  0.95: right 0.123, p^41 0.122",
           "p  0.99: right 0.661, p^41 0.662", "p 0.999: right 0.965, p^41 0.960",
           "p for 0.9 at 41 steps: 0.9974"],
          ["Right 0.012, 0.123, 0.661 and 0.965", "$p^{41}$ of 0.013, 0.122, 0.662 and 0.960",
           "$p = 0.9^{1/41} = 0.9974$"])
    check(run("ex2_window.py"),
          ["memory 10 steps: the longest task done is 11 steps",
           "memory 20 steps: the longest task done is 20 steps",
           "memory 40 steps: the longest task done is 41 steps"],
          ["A memory of 10 steps completes tasks of up to 11 steps, of 20 up to 20, of 40 up to 41"])
    check(run("ex3_drift.py"),
          ["drift  0.0  replan False: right 400 of 400,  41.0 steps",
           "drift 0.01  replan False: right 338 of 400,  41.0 steps",
           "drift 0.03  replan False: right 198 of 400,  41.0 steps",
           "drift  0.1  replan False: right  29 of 400,  41.0 steps",
           "drift 0.01  replan True : right 400 of 400,  41.8 steps",
           "drift 0.03  replan True : right 400 of 400,  44.9 steps",
           "drift  0.1  replan True : right 400 of 400,  60.2 steps"],
          ["right 338, 198 and 29 times, always in 41.0 steps",
           "right 400 times each, in 41.8, 44.9 and 60.2 steps"])


def test_ex4_ex5_ex6():
    out = run("ex4_retries.py")
    gone = [int(x) for x in re.findall(r"gone -> +(\d+) steps", out)]
    assert gone == [13, 14, 15, 17, 22]
    assert re.findall(r"flaky -> right (\w+) +in (\d+)", out) == [
        ("False", "13"), ("False", "14"), ("True", "43"), ("True", "43"), ("True", "43")]
    check(out, [], ["stop after 13, 14, 15, 17 and 22 steps, blocked",
                    "1 and 2 tries stop blocked after 13 and 14 steps, and 3 or more finish "
                    "right in 43 steps"])
    check(run("ex5_check_cost.py"),
          ["no check: right 51, 321.6 steps a right run",
           "cost 0.1 recall 0.5: right 119,  155.3", "cost 0.1 recall 0.9: right 322,   58.7",
           "cost 0.1 recall 1.0: right 400,   47.5", "cost 0.5 recall 0.5: right 119,  211.8",
           "cost 0.5 recall 0.9: right 322,   80.0", "cost 0.5 recall 1.0: right 400,   64.8",
           "cost 1.0 recall 0.5: right 119,  282.4", "cost 1.0 recall 0.9: right 322,  106.7",
           "cost 1.0 recall 1.0: right 400,   86.3"],
          ["51 runs are right, at 321.6 steps", "155.3, 58.7 and 47.5", "211.8, 80.0 and 64.8",
           "282.4, 106.7 and 86.3"])
    check(run("ex6_save_every.py"),
          ["save every  1: wrong  0 of 400, 2.4 steps beyond 41",
           "save every  5: wrong  8 of 400, 4.3 steps beyond 41",
           "save every 10: wrong  6 of 400, 7.0 steps beyond 41"],
          ["no release of 400 is wrong, and the runs take 2.4 steps beyond 41",
           "Every 5th step, 8 are wrong and 4.3 steps; every 10th, 6 and 7.0"])


def test_ex7():
    check(run("ex7_span.py"),
          ["error 0.01  steps a run, checking every 2:  63.0  5:  51.8  10:  49.2  20:  50.4",
           "error 0.05  steps a run, checking every 2:  68.8  5:  64.9  10:  76.8  20: 125.1",
           "error  0.1  steps a run, checking every 2:  77.2  5:  83.3  10: 126.2  20: 276.4"],
          ["63.0, 51.8, 49.2 and 50.4 steps a run, best at 10",
           "68.8, 64.9, 76.8 and 125.1, best at 5", "77.2, 83.3, 126.2 and 276.4, best at 2"])
    assert [round(e ** -0.5, 1) for e in (0.01, 0.05, 0.1)] == [10.0, 4.5, 3.2]


def test_ex8():
    check(run("ex8_horizon.py"),
          ["plan    50 % horizon    24.3 steps, slope 1.45",
           "replan  50 % horizon    30.9 steps, slope 1.40",
           "check   50 % horizon   411.6 steps, slope 0.90"],
          ["24.3 steps, with slope 1.45", "30.9, with 1.40", "411.6, with 0.90"])
    assert round(math.log(0.5) / math.log(0.98)) == 34 and "$0.98^n = 0.5$ at 34 steps" in SOL


def test_problem():
    out = run("pb_hundred.py")
    check(out,
          ["per-step error at most 0.00104, success at least 0.99896",
           "error 0.00104: right 0.885, 101.0 steps", "error 0.02000: right 0.123, 101.0 steps",
           "needs recall 0.948", "recall  0.9, cost 0.2: right 0.807, 123.4 steps",
           "recall 0.95, cost 0.2: right 0.896, 123.6 steps",
           "recall 0.99, cost 0.2: right 0.978, 123.7 steps",
           "needs f >= 0.948; with recall 0.9, f >= 1.053",
           "f  0.5, recall 1, cost 0.2: right 0.357, 112.2 steps",
           "f 0.95, recall 1, cost 0.2: right 0.896, 122.5 steps",
           "f  1.0, recall 1, cost 0.2: right 1.000, 123.7 steps",
           "recall 0.9): 0.814;", "recall 0.9): 0.817"],
          ["(1) $1 - 0.9^{1/101} = 0.00104$", "(2) Right 0.885", "(3) Right 0.123",
           "a recall of at least 0.948", "right 0.807, 0.896 and 0.978 of the time",
           "$f \\ge 1.053$", "right 0.357, 0.896 and 1.000 of the time, in 112.2, 122.5 and 123.7",
           "(16) $(1 - 0.05 \\times 0.1)^{41} = 0.995^{41} = 0.814$",
           "(18) $(1 - 0.02 \\times 0.1)^{101} = 0.998^{101} = 0.817$", "(19) It measured 0.775"])
    assert round(math.log(0.9) / math.log(0.98), 1) == 5.2 and "5.2$: five steps" in SOL
    assert round(101 * 0.2, 1) == 20.2 and "20.2 for its checks" in SOL


def test_interview_numbers():
    assert round(0.98 ** 10, 2) == 0.82 and round(0.98 ** 50, 2) == 0.36
    assert round(0.98 ** 100, 2) == 0.13 and "0.82 at 10 steps, 0.36 at 50 and 0.13 at 100" in SOL
    assert round(0.9 ** 0.1, 4) == 0.9895 and round(0.9 ** 10, 2) == 0.35
    assert round(0.2 ** 0.01, 3) == 0.984 and "$0.2^{1/100} = 0.984$" in SOL
