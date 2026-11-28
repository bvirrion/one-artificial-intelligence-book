"""Every number in chapter 1's solutions, recomputed or checked against the exercise scripts' output. Exercises 1
and 5 are exact (5 reads s07's captured output); the others are measured, so their numbers are checked against the
ranges the solutions' words allow."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/hardware/solutions/01-what-a-training-step-costs.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=900).stdout


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", line)]


def test_arithmetic():
    assert 2 * 64 * 64 * 50_000 == 409_600_000 and "\\approx 410$ million" in SOL
    assert 16 * 942_848 == 15_085_568 and "BASE has 942\\,848 parameters" in SOL
    assert 8 * 128 == 16 * 64 == 1_024 and "Both shapes hold 1\\,024 tokens a step" in SOL


def test_exact_exercises():
    out = run("ex1_flops_by_hand.py")
    for printed, quoted in [("2,097,152", "2\\,097\\,152"), ("524,288", "524\\,288"), ("4,194,304", "4\\,194\\,304"),
                            ("4,325,376", "4\\,325\\,376"), ("19,005,440", "19\\,005\\,440"),
                            ("19,308,544", "19\\,308\\,544"), ("98.4%", "98.4\\,\\%"), ("22.4%", "22.4\\,\\%")]:
        assert printed in out and quoted in SOL
    out = run("ex5_amdahl.py")
    assert "k=2: 1.35  k=10: 1.87  k=1000: 2.07" in out and "about 1.35 for $k = 2$, 1.87 for $k = 10$ and 2.07" in SOL
    assert "k=1000: 1.11" in out and "buys at most 1.11" in SOL
    assert "k=1000: 1.08" in out and "the bookkeeping class at most 1.08" in SOL
    assert "10 times faster: 1.77" in out and "buys 1.77" in SOL


@pytest.mark.reference
def test_measured_exercises():
    """Times on this laptop: only ratios and orderings, which survive a busy machine, are checked."""
    med, mean, lo, hi = nums(run("ex2_percentiles.py").splitlines()[0])
    assert 0.97 < mean / med < 1.15 and 0.8 < lo / med <= 1 and 1.1 < hi / med < 3
    rec = run("ex3_no_grad.py").splitlines()
    assert all(0.5 < nums(line)[1] < 0.95 for line in rec[1:]) and "about three quarters" in SOL
    for line in run("ex4_loss_cost.py").splitlines():
        v = nums(line)
        assert 0.5 < v[3] < 1.5 and 1 < v[4] < 8 and v[5] > 8 * v[4]
    rows = run("ex6_record_function.py").splitlines()
    totals = [nums(line)[0] for line in rows[:4]]
    assert 1.2 < totals[1] / totals[0] < 1.9 and all(nums(line)[1] < 1 for line in rows[:4])
    assert 0.9 < sum(totals) / nums(rows[4])[0] < 1.1
    plain, slow, ratio = run("ex7_attribution_check.py").splitlines()
    p, s, r = nums(plain), nums(slow), nums(ratio)
    assert p[2] == s[2] == 6.2819 and "6.2819 in both runs" in SOL
    assert 0.1 < s[0] - p[0] < 2.5 and 0.4 < s[1] - p[1] < 1.6 and 0.95 < r[0] < 1.15 and r[1] < r[0] < r[2]  # sub-ms: either order
    nosync, sync = run("ex8_async.py").splitlines()
    assert nums(nosync)[-1] < 1 and 99 < nums(sync)[-1] < 115


@pytest.mark.reference
def test_problem():
    lines = run("pb_budget.py").splitlines()
    step = nums(lines[10])
    assert 0.8 < step[2] < 1.25
    assert "predicted 68 to 82\\,ms" in SOL and "measured 73 to 75\\,ms" in SOL
    adam, copies = nums(lines[9]), nums(lines[7])
    assert adam[2] < 0.7 and copies[2] > 1.8
    mm = nums(lines[11])
    assert 0.75 < mm[1] / mm[0] < 1.35
