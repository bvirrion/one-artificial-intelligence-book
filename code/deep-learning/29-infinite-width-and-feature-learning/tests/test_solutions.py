"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "29-infinite-width-and-feature-learning"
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
    for c in line.replace(",", "").split():
        try:
            found.append(float(c))
        except ValueError:
            pass
    return [f for f in found if not math.isnan(f)]


def test_exercise_1_diagonal():
    assert 3 / 2 - 1 / 4 == 5 / 4 and 5 / 4 + 5 / 4 + 2 * (1 / 2 - 1 / 4) == 3
    assert round(math.sqrt(3 / 100), 2) == 0.17 and round(math.sqrt(3 / 4_096), 3) == 0.027
    assert "0.17 at width 100 and 0.027 at width 4\\,096" in SOL
    diagonal = [0.974, 1.174, 1.24, 1.315, 1.098]
    assert all(abs(d - 1) <= 2 * 0.1732 for d in diagonal) and "between 0.974 and 1.315" in SOL
    assert round(max(abs(d - 1) for d in (0.948, 1.087)) / math.sqrt(3 / 4_096), 1) == 3.2
    assert "at most 3.2 of them from 1" in SOL
    assert "diagonal from 0.948 to 1.087" in out("s02_jacobian")


def test_exercise_2_memory():
    cap = 1.5e9
    assert max(n for n in range(1, 1_000) if 16 * n * n * 4_096 <= cap) == 151
    block = 2 * 32 * 32 * 4_096 * 8
    assert block == 67_108_864 and int((cap - block) // 98_304) == 14_576
    assert "allows 14\\,576 points" in SOL and "$N \\le 151$" in SOL
    assert round(2 * 32 * 32 * 1e6 * 8 / 1e9, 1) == 16.4
    assert max(b for b in range(1, 40) if 1.6e7 * b * b <= cap) == 9

    def planned(n, b):
        return (n * 3e6 + 2 * min(n, b) ** 2 * 1e6) * 8

    assert max(n for n in range(1, 100) if planned(n, 9) <= cap) == 8
    assert round(planned(8, 9) / 1e9, 3) == 1.216 and round(planned(9, 9) / 1e9, 3) == 1.512
    assert "8 points fit, at $1.024 + 0.192 = 1.216$ GB" in SOL


def test_exercise_3_standard():
    printed = [numbers(line)[-1] for line in out("s07_standard").splitlines()[2:]]
    widths = [64, 256, 1_024, 4_096, 16_384]
    assert [round(0.5 + 1 / n, 4) for n in widths] == [0.5156, 0.5039, 0.501, 0.5002, 0.5001]
    assert "0.5156, 0.5039, 0.5010, 0.5002 and 0.5001" in SOL
    assert printed == [0.5327, 0.5058, 0.4965, 0.5008, 0.5061]
    tops = [numbers(line)[1] for line in out("s08_rate").splitlines()[2:]]
    assert [round(2 / t, 5) for t in tops] == [0.11905, 0.0097, 0.00059]
    assert "$2/16.8 = 0.119$" in SOL and "$2/206.1 = 0.0097$" in SOL and "$2/3\\,363.2 = 0.00059$" in SOL


@pytest.mark.reference
def test_exercise_4_harmonics():
    text = run("harmonics.py")
    rows = {int(numbers(line)[0]): numbers(line)[1:] for line in text.splitlines()[1:]}
    assert rows[0] == [0.30434] and rows[1] == [0.25, 0.25, 0.0] and rows[2] == [0.07918, 0.07918, 0.0]
    assert abs(rows[3][0]) < 5e-6 and rows[3][2] == 0.25 and abs(rows[5][0]) < 5e-6 and rows[5][2] == 0.25
    assert rows[4] == [0.00894, 0.00894, 0.0001]
    for value in ("0.30434", "0.25000", "0.07918", "0.00894"):
        assert value in TEX


def test_exercise_4_fourier():
    assert round(3 / math.pi**2, 5) == 0.30396 and "$3/\\pi^2 = 0.30396$" in SOL
    two = (20 / (9 * math.pi**2) - 2 / (3 * math.pi**2)) / 2
    assert round(two, 4) == 0.0788 and abs(two - 0.07918) < 5e-4


@pytest.mark.reference
def test_exercise_5_monte_carlo():
    text = run("monte_carlo.py")
    table = [numbers(line) for line in text.splitlines()[1:]]
    gaps = [round(r[3] - r[2], 5) for r in table]
    assert gaps == [0.00206, 0.00133, 0.00072, -0.00031, -0.00054]
    assert "0.00206, 0.00133, 0.00072, $-0.00031$ and $-0.00054$" in SOL
    assert table[3][2] == -0.0065 and "sum to $-0.0065$" in SOL


def test_exercise_5_algebra():
    lam = math.cos(2.0)
    first = (lam * (math.pi - 2.0) + math.sqrt(1 - lam**2)) / (2 * math.pi)
    second = lam * (math.pi - 2.0) / (2 * math.pi)
    assert first > 0 > second and round(first + second, 4) == -0.0065
    assert round(1 / (2 * math.pi), 3) == 0.159 and round(math.sqrt(3 / 1e6), 4) == 0.0017


@pytest.mark.reference
def test_exercise_6_gap_time():
    text = run("gap_time.py")
    gap = {(int(numbers(line)[0]), int(numbers(line)[1])): numbers(line)[2] for line in text.splitlines()[1:]}
    ratios = [gap[(1024, s)] / gap[(4096, s)] for s in (10, 100, 1_000)]
    assert [round(r, 2) for r in ratios] == [6.43, 2.17, 1.95]
    assert "$0.0045/0.0007 = 6.4$" in SOL and "$0.0193/0.0089 = 2.2$" in SOL and "$0.0551/0.0282 = 1.95$" in SOL
    assert gap[(1024, 1_000)] == 0.0551 and "0.0551" in out("s10_regression")


@pytest.mark.reference
def test_exercise_7_spectrum():
    text = run("spectrum.py")
    rows = {int(numbers(line)[0]): numbers(line)[1:] for line in text.splitlines()[1:7]}
    assert [rows[r][1] for r in (1, 2, 10, 30, 100, 300)] == [5, 104, 453, 2_772, 15_057, 58_921]
    assert rows[1][2] == 0.0067 and round(rows[1][0] / rows[2][0]) == 15
    assert "share of |y|^2 on the first 10 eigenvectors 0.576, first 30 0.722" in text
    assert round(1 - 0.01 ** (1 / 1_000), 4) == 0.0046 and rows[10][0] > 0.0046 > rows[30][0]
    assert "(5, 104 and 453 steps)" in SOL and "(2\\,772)" in SOL and "72.2\\,\\%" in SOL and "58\\,921" in SOL


@pytest.mark.reference
def test_exercise_8_narrow():
    text = run("narrow.py")
    assert "limit kernel: 1,738 steps to 0.03, test accuracy 0.965" in text
    accs = [numbers(line)[1:] for line in text.splitlines()[2:5]]
    images = [[round(a * 397) for a in row] for row in accs]
    assert images == [[375, 382, 384], [380, 386, 385], [378, 381, 384]]
    assert round(0.965 * 397) == 383
    assert "375, 380 and 378" in SOL and "382, 386 and 381" in SOL and "384, 385 and 384" in SOL


@pytest.mark.reference
def test_problem_tables_are_the_script():
    text = run("lazy.py")
    lines = text.splitlines()
    for row in ("    64                                      0.16945   0.06018   0.02091",
                "   256                                      0.04728   0.02286   0.01034",
                " 1,024                                      0.01853   0.00830   0.00369",
                " 4,096                                      0.00650   0.00245   0.00127"):
        assert row in lines
    flips = [numbers(line) for line in lines[6:11]]
    assert [r[0] for r in flips] == [1, 4, 16, 64, 256]
    assert [r[2] for r in flips] == [132, 30, 6, 1, 1] and all(r[2] == r[3] for r in flips)
    assert [r[1] for r in flips] == [2.37649, 0.59133, 0.14738, 0.03684, 0.00921]
    assert [r[4] for r in flips] == [0.05324, 0.02053, 0.00997, 0.00297, 0.00295]
    for value in ("0.16945", "0.00127", "2.37649", "132 & 132", "0.00295"):
        assert value in TEX


def test_problem_answers():
    t = {64: (0.16945, 0.06018, 0.02091), 256: (0.04728, 0.02286, 0.01034),
         1024: (0.01853, 0.00830, 0.00369), 4096: (0.00650, 0.00245, 0.00127)}
    slopes = [round(math.log(t[4096][i] / t[64][i]) / math.log(64), 2) for i in range(3)]
    assert slopes == [-0.78, -0.77, -0.67] and "= -0.78$ at $\\alpha = 1$, $-0.77$ at $\\alpha = 4$" in SOL
    exps = [round(math.log(t[w][2] / t[w][0]) / math.log(16), 2) for w in (64, 256, 1024, 4096)]
    assert exps == [-0.75, -0.55, -0.58, -0.59] and "$-0.75$ at width 64, $-0.55$ at 256" in SOL
    moved = [2.37649, 0.59133, 0.14738, 0.03684, 0.00921]
    assert [round(a / b, 3) for a, b in zip(moved, moved[1:], strict=False)] == [4.019, 4.012, 4.001, 4.0]
    switches = [264, 60, 12, 2, 2]
    assert [round(a / b, 1) for a, b in zip(switches, switches[1:], strict=False)] == [4.4, 5.0, 6.0, 1.0]
    assert round(0.05324 / 256, 5) == 0.00021 and round(0.00295 / 0.00021) == 14
    crossings = []
    for i in range(3):
        widths = sorted(t)
        for a, b in zip(widths, widths[1:], strict=False):
            if t[a][i] > 0.01 >= t[b][i]:
                s = math.log(t[b][i] / t[a][i]) / math.log(4)
                crossings.append(a * (0.01 / t[a][i]) ** (1 / s))
    assert [round(c, -1) for c in crossings] == [2_320, 790, 270]
    assert "about 2\\,300 units" in SOL and "at about 790" in SOL and "at about 270" in SOL
    assert round(math.sqrt(0.07918 / 0.00894), 1) == 3.0 and "three times the move" in SOL
    assert round(math.sqrt(2 / math.pi), 2) == 0.8


def test_interview_numbers():
    assert 1_000 * 1e8 * 8 / 1e9 == 800 and "800 GB" in SOL and 1_000**2 * 8 / 1e6 == 8
    assert "0.0030, both at $\\alpha = 64$ and at $\\alpha = 256$" in SOL


def test_problem_kernel_change_on_the_circle_is_the_figure_mean():
    rows = (ROOT / f"figdata/deep-learning/{NAME}/change.csv").read_text(encoding="utf8").splitlines()
    circle = {int(r.split(",")[0]): float(r.split(",")[7]) for r in rows[1:]}
    assert round(circle[64], 3) == 0.129 and round(circle[4096], 4) == 0.0066
    assert "width 64 (0.129 and 0.169) and nearly agree at 4\\,096 (0.0066 and 0.0065)" in SOL
