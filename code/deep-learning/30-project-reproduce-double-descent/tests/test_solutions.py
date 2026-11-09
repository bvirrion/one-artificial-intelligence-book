"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "30-project-reproduce-double-descent"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def numbers(line):
    found = []
    for c in line.replace(",", "").replace("(", " ").replace(")", " ").replace("/", " ").split():
        try:
            found.append(float(c))
        except ValueError:
            pass
    return found


def blocks(text):
    """The threshold script's tables, by k: {k: {n: [error, loss, ridge error, ridge loss]}}."""
    tables, k = {}, None
    for line in text.splitlines():
        if line.startswith("k ="):
            k = int(line.split()[2])
            tables[k] = {}
        else:
            values = [float(v) for v in line.replace(",", "").split()]
            tables[k][int(values[0])] = values[1:]
    return tables


def test_exercise_1_counts():
    assert round(990 / 207, 1) == 4.8 and round(9_990 / 207, 1) == 48.3
    assert 207 * 40 + 10 == 8_290 and 207 * 50 + 10 == 10_360 and 207 * 100 + 10 == 20_710
    assert "$w = 990/207 = 4.8$" in SOL and "$w = 9\\,990/207 = 48.3$" in SOL
    assert "$n = 1\\,036$" in SOL and "$n = 2\\,071$" in SOL


@pytest.mark.reference
def test_exercise_2_noise_count():
    text = run("noise_count.py")
    assert "noise 0.15: 162 labels redrawn, 19 to their own class, 143 changed" in text
    assert "noise 0.3: 307 labels redrawn, 34 to their own class, 273 changed" in text
    assert round(math.sqrt(1_000 * 0.15 * 0.85), 1) == 11.3 and round(12 / 11.29, 1) == 1.1
    assert round(math.sqrt(1_000 * 0.3 * 0.7), 1) == 14.5 and round(7 / 14.49, 1) == 0.5
    assert "picks 162 and changes 143" in SOL and "picks 307 and changes 273" in SOL
    assert round(0.15 * 0.9, 3) == 0.135 and "$p = 0.135$" in SOL


def test_exercise_3_noise_floor():
    lines = out("s06_length").splitlines()
    grid = {int(numbers(line)[0]): numbers(line)[2::2] for line in lines[3:16]}
    floor = 0.143
    first = {w: next((i for i, v in enumerate(train) if v < floor), None) for w, train in grid.items()}
    assert first[5] is None and first[10] is None
    assert [first[w] for w in (15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 400)] == [4, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0]
    assert grid[15][4] == 0.122 and grid[20][3] == 0.120 and grid[30][2] == 0.141 and grid[40][2] == 0.109
    assert grid[50][1] == 0.142 and grid[100][1] == 0.087 and grid[150][0] == 0.138 and grid[400][0] == 0.079
    assert min(grid[5]) == 0.555 and max(grid[5]) == 0.604 and min(grid[10]) == 0.265 and max(grid[10]) == 0.376


def test_exercise_4_seeds():
    text = run("seeds.py")
    table = {int(numbers(line)[0]): numbers(line)[1:] for line in text.splitlines()[1:]}
    per_draw = [max(table, key=lambda k, s=s: table[k][s]) for s in range(5)]
    assert per_draw == [450, 500, 500, 400, 500]
    medians = {k: sorted(v)[2] for k, v in table.items()}
    assert [medians[k] for k in (250, 400, 450, 500, 550, 600, 1_000)] == [0.252, 0.476, 17.884, 5.941, 1.591, 0.522,
                                                                          0.119]
    assert max(medians, key=medians.get) == 450
    assert min(table[1_000]) == 0.114 and max(table[1_000]) == 0.122
    assert "(484.3)" in SOL and "(188.7, 87.8 and 5.94)" in SOL and "(255.1)" in SOL
    assert "0.252, 0.476, 17.9, 5.94, 1.59, 0.522 and 0.119" in SOL


@pytest.mark.reference
def test_exercise_5_early():
    text = run("early.py")
    table = {int(numbers(line)[0]): numbers(line)[1:] for line in text.splitlines()[1:]}
    assert all(r[2] in (250, 500) for r in table.values())
    best = {w: r[1] for w, r in table.items()}
    assert best[5] == 0.552 and best[10] == 0.311 and best[150] == 0.211 and best[200] == 0.215 and best[400] == 0.219
    assert min(best, key=best.get) == 150 and best[50] == 0.219
    late = [r[0] for w, r in table.items() if w >= 15]
    assert min(late) == 0.318 and max(late) == 0.386 and "widths 15 to 400 read 0.318 to 0.386" in SOL


@pytest.mark.reference
def test_exercise_6_paired():
    text = run("paired.py")
    lines = text.splitlines()
    assert "+0.004 +0.006 +0.025 +0.037 +0.012" in lines[0] and "mean / (sd / sqrt 5) +2.67" in lines[0]
    assert "+0.002 +0.020 -0.006 -0.017 -0.012" in lines[1] and "-0.38" in lines[1]
    assert "-0.050 -0.061 -0.050 -0.055 -0.046" in lines[2] and "-19.99" in lines[2]
    assert round(0.0168 / math.sqrt(0.0110**2 / 5 + 0.0102**2 / 5), 2) == 2.50
    assert round(math.sqrt(0.0110**2 + 0.0102**2), 4) == 0.0150
    assert "$2.67$, $-0.38$ and $-19.99$" in SOL and "= 2.50$" in SOL


def test_exercise_7_counting():
    assert round((1_000 * 10 - 10) / 207, 1) == 48.3 and "$w = 48.3$" in SOL
    assert round(3_115 / 1_000) == 3 and "about three per image" in SOL


def test_exercise_8_gradient_time():
    text = run("gd_time.py")
    assert text.startswith("largest s^2 24142.2")
    table = {float(line.split()[0]): numbers(line)[1:] for line in text.splitlines()[2:]}
    tests = {t: r[2] for t, r in table.items()}
    assert min(tests, key=tests.get) == 1e5 and tests[1e5] == 0.025
    assert tests[10.0] == 0.134 and tests[1e7] == 0.108 and tests[1e10] == 0.451 and tests[1e12] == 0.466
    assert table[10.0][0] == 0.3526 and table[1e12][0] == 0.0011
    assert round(24_142.2 * math.log(2) / 1e5, 2) == 0.17 and "= 0.17$" in SOL
    assert "0.466" in out("s01_exact") and "0.028" in out("s02_threshold")


def test_problem_table_is_the_script():
    tables = blocks(run("threshold.py"))
    for n, row in tables[200].items():
        r4 = tables[400][n]
        cell = f"{n:,}".replace(",", "\\,") + f" & {row[0]:.3f} & {row[1]:.3f} & {r4[0]:.3f} & {r4[1]:.3f} \\\\"
        assert cell in TEX, cell


def test_problem_answers():
    tables = blocks(run("threshold.py"))
    k200, k300, k400 = tables[200], tables[300], tables[400]
    assert max(k200, key=lambda n: k200[n][1]) == 200 and max(k400, key=lambda n: k400[n][1]) == 400
    assert max(k200, key=lambda n: k200[n][0]) == 200 and max(k400, key=lambda n: k400[n][0]) == 400
    worse400 = [n for n in k400 if 150 < n < 600 and k400[n][0] > k400[150][0]]
    assert worse400 == [250, 300, 350, 400, 450, 500] and k400[150][0] == k400[200][0] == 0.083
    assert min(n for n in k400 if n > 400 and k400[n][0] < 0.083) == 600
    assert [n for n in k200 if 100 < n < 250 and k200[n][0] > k200[100][0]] == [150, 200]
    assert min(n for n in k200 if n > 200 and k200[n][0] < k200[100][0]) == 250
    assert [n for n in k300 if 150 < n < 400 and k300[n][0] > k300[150][0]] == [200, 250, 300, 350]
    assert k300[400][0] == k300[150][0] == 0.106 and k300[450][0] == 0.076
    assert min(k300[n][0] for n in (200, 250, 300, 350)) == 0.131 and max(k300[n][0] for n in k300) == 0.549
    assert all(k400[n][1] > k400[150][1] for n in k400 if n > 150) and k400[1_400][1] == 0.196
    assert round(math.sqrt(0.035 * 0.965 / 397), 3) == 0.009 and round(0.038 * 397) - round(0.033 * 397) == 2
    assert round(k400[200][2] * 397) == 21 and round(k400[250][2] * 397) == 25
    ridge = [k400[n][3] for n in sorted(k400)]
    assert all(b < a for a, b in zip(ridge, ridge[1:], strict=False))
    assert k400[1_400][2] == 0.015 and k400[1_400][0] == 0.020
    assert (k400[500][0], k400[500][1], k400[800][0], k400[800][1]) == (0.093, 1.228, 0.028, 0.875)
    assert round(8 * math.log2(1.25), 1) == 2.6 and "$8 \\log_2 1.25 = 2.6$" in SOL
    assert round(10_360 / 3.115, -2) == 3_300 and round(1_036 / 750, 2) == 1.38
    assert 8 * (0.25 + 0.5 + 0.75 + 1 + 1.25 + 1.5 + 2) == 58
    assert "1.04 to 1.38 times" in SOL and "$8 \\times 7.25 = 58$" in SOL
    assert round(200 / 300, 2) == 0.67 and round(350 / 300, 2) == 1.17 and "$[0.67k, 1.17k]$" in SOL


def test_interview_numbers():
    assert "of 1.7 points" in SOL and "10\\,360 parameters" in SOL
