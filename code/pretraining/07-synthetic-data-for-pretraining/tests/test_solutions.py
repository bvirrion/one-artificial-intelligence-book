"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/07-synthetic-data-for-pretraining.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
Z = 1.959964 + 0.841621  # z at 0.975 and at 0.8


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def test_exercises():
    read = [d * 2_048_000 / 9.6 for d in (0.05, 0.2, 0.35, 0.5, 0.65)]
    assert round(2_048_000 / 9.6) == 213_333 and [round(r / 7800, 2) for r in read[:3]] == [1.37, 5.47, 9.57]
    assert round(7800 * math.exp(-read[1] / 7800)) == 33 and 7800 * math.exp(-read[2] / 7800) < 1
    assert [round(r / 7800) for r in read[3:]] == [14, 18]
    N, n = 7800, 4000
    assert round(N * (1 - math.exp(-n / N)), 1) == 3129.3 and round(N * (1 - (1 - 1 / N) ** n), 1) == 3129.5
    a, b = (1 - 1 / N) ** n, (1 - 2 / N) ** n
    assert round(math.sqrt(N * (N - 1) * b + N * a - N * N * a * a), 1) == 21.0
    assert round(math.log(0.01) / math.log(1 - 1 / N), 2) == 35918.02 and round(35919 / N, 1) == 4.6
    assert round(1 - math.exp(-1), 3) == 0.632 and [round(1 - math.exp(-c), 3) for c in (2, 3)] == [0.865, 0.950]
    assert round((37 * 0.757 + 86 * 0.047 + 71 * 0.577 + 106 * 0.009) / 300, 3) == 0.247
    assert 4 + 8 + 42 + 4 + 1 + 2 == 61 and 4 + 1 + 2 == 7 and round(1060 - 0.933 * 1060) == 71
    seeds = (3.249, 3.238, 3.249)
    s = sd(seeds)
    assert round(sum(seeds) / 3, 4) == 3.2453 and round(s, 4) == 0.0064
    assert round(Z * s * math.sqrt(2), 3) == 0.025 and round(2 * (Z * s / 0.026) ** 2, 2) == 0.94
    lo, hi = 0.0506, 7.378  # chi-square with 2 degrees of freedom at 0.025 and 0.975
    assert round(math.sqrt(2 / hi), 2) == 0.52 and round(math.sqrt(2 / lo), 2) == 6.29
    assert round(math.sqrt(2 / hi) * s, 4) == 0.0033 and round(math.sqrt(2 / lo) * s, 3) == 0.040
    assert round(2 * (2.80 * 0.040 / 0.026) ** 2, 1) == 37.1 and math.ceil(2 * (Z * math.sqrt(2 / lo) * s / 0.026) ** 2) == 38


def test_problem():
    assert round(Z, 3) == 2.802
    assert round(Z * 1.2 * math.sqrt(2), 2) == 4.75
    assert round(2 * (Z * 1.2 / 1.5) ** 2, 2) == 10.05 and round(2 * (Z * 1.2) ** 2, 1) == 22.6
    assert round(Z * 0.008 * math.sqrt(0.5), 4) == 0.0158
    base, treated = (41.0, 39.8, 42.1, 40.5), (42.5, 41.2, 43.0, 42.9)
    assert round(sum(base), 1) == 163.4 and round(sum(treated), 1) == 169.6
    diff = sum(treated) / 4 - sum(base) / 4
    assert round(sum(base) / 4, 2) == 40.85 and round(sum(treated) / 4, 2) == 42.40 and round(diff, 2) == 1.55
    assert round(Z * 1.2 * math.sqrt(0.5), 2) == 2.38 and round(diff / (1.2 * math.sqrt(0.5)), 2) == 1.83
    pooled = math.sqrt((sd(base) ** 2 + sd(treated) ** 2) / 2)
    assert (round(sd(base), 3), round(sd(treated), 3), round(pooled, 3)) == (0.968, 0.829, 0.901)
    assert round(diff / (pooled * math.sqrt(0.5)), 2) == 2.43
    assert round(2.430 - 2.411, 3) == 0.019 and 0.019 > Z * 0.008 * math.sqrt(0.5)
    assert round(sd((0.247, 0.270, 0.727)), 2) == 0.27


def test_exercise_7_arithmetic():
    assert round(3.595 - 3.249, 2) == 0.35 and round(3.419 - 3.249, 2) == 0.17
    assert [round(b - a, 2) for a, b in ((3.546, 3.695), (3.695, 3.792), (3.792, 3.856))] == [0.15, 0.10, 0.06]
    assert [round(b - a, 2) for a, b in ((3.595, 3.808), (3.808, 3.962), (3.962, 4.092))] == [0.21, 0.15, 0.13]
    assert math.ceil(102_400 / 9) == 11_378 and round(2_048_000 / (102_400 + 11_378)) == 18


def test_numbers_are_in_the_solutions():
    for s in ("3\\,710\\,719 tokens", "20\\,344 lines, 195\\,302 tokens, 2.6 per pair", "588 pairs never appear, against 574.6",
              "96\\,633 lines, 12.4 per pair", "26.7 to 198.2 times", "$d \\times 213\\,333$ lines", "1.37 per pair",
              "5.47 at 20\\,\\%", "9.57 at 35\\,\\%", "about 33 pairs short", "14 to 18 times", "= 3\\,129.5$",
              "is 21.0", "= 35\\,918.02$: 35\\,919 lines, about $4.6 N$", "0.757 of the 37", "0.577 of the 71",
              "0.047 of the 86", "0.009 of the 106", "right 0.813 of the time and the units digit only 0.340",
              "$53+98=150$, $39+83=120$, $61+67=130$", "Of 1\\,060 sentences, 71", "42 name two children",
              "8 one child and two animals", "4 a child and no animal", "7 more than two names", "$1 - e^{-1} = 0.632$",
              "0.628 of the 4\\,508", "0.865 to 0.950; 0.896", "0.264", "0.518", "0.864", "0.999", "0.155, 0.340, 0.686 and 0.990",
              "mean 3.2453", "$s = 0.0064$", "= 0.025$", "= 0.94$", "0.0506 and 7.38", "$0.52\\,s = 0.0033$",
              "$6.29\\,s = 0.040$", "= 37.1$, so 38 seeds", "= 1.960 + 0.842 = 2.802$", "= 4.75$ points", "= 10.05$: 11 seeds",
              "= 22.6$: 23 seeds", "= 0.0158$", "$163.4/4 = 40.85$", "$169.6/4 = 42.40$", "difference of 1.55",
              "= 2.38$", "= 1.83$", "0.968 and 0.829, pooled 0.901", "= 2.43$ on 6 degrees of freedom",
              "$2.430 - 2.411 = 0.019$", "a standard deviation of 0.27", "it falls by 1.01 while real text gets worse by 0.16",
              "on 0.907 of the held-out windows, text at 1.0 on 0.715", "scores 3.419 on real text",
              "3.595 against 3.249, about half, 0.17", "3.546, 3.695, 3.792 and 3.856, against 3.595, 3.808, 3.962 and 4.092",
              "by 0.15, 0.10 and 0.06", "loses 0.21, 0.15 and 0.13", "11\\,378 tokens of the books, read about eighteen times"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("doses.py")
    assert "3,710,719 tokens of books; 7,800 pairs in the pool" in out
    assert "    5%    20,344     195,302       2.6                  588     574.6" in out
    assert "   20%    96,633     927,677      12.4                    1       0.0" in out
    assert "   80% 1,546,133  14,842,877     198.2                    0       0.0" in out
    out = run("tails.py")
    assert "                     1   4,508   0.628   0.264   0.155" in out
    assert "                   2-3   3,417   0.896   0.518   0.340" in out
    assert "                  4-15   4,224   0.995   0.864   0.686" in out
    assert "            16 or more   2,549   1.000   0.999   0.990" in out and "never had: 0" in out


@pytest.mark.reference
def test_exercise_training_runs():
    out = run("carry.py")
    for row in ("     carry  2 digits    37   0.757", "     carry  3 digits    86   0.047", "  no carry  2 digits    71   0.577",
                "  no carry  3 digits   106   0.009", "units digit right: 0.340", "tens digit right: 0.813",
                "['53+98=150', '39+83=120', '61+67=130'"):
        assert row in out, row
    out = run("story_errors.py")
    assert "71 sentences outside the grammar" in out and "'Lea said, \"Loook, a shiny shell!\"'" in out
    assert "[((1, 0), 4), ((1, 2), 8), ((2, 1), 42), ((2, 2), 4), ((2, 3), 1), ((3, 1), 2)]" in out


@pytest.mark.reference
def test_exercise_generation_runs():
    out = run("detect_temperature.py")
    assert "temperature 0.7: accuracy 0.907 on 2,000 held-out windows" in out
    assert "temperature 1.0: accuracy 0.715 on 2,000 held-out windows" in out
    out = run("keep_real.py")
    for row in ("     books           3.249", "   control           3.419", "         1           3.546",
                "         2           3.695", "         3           3.792", "         4           3.856"):
        assert row in out, row
