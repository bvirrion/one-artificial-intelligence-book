"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "27-the-generalisation-puzzle"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def rows(text):
    """The rows of a printed table that start with a number, as lists of floats."""
    table = []
    for line in text.splitlines():
        cells = line.replace(",", "").split()
        if cells and cells[0].replace(".", "").isdigit():
            table.append([float(c) for c in cells if c.replace(".", "").replace("e+", "").isdigit()])
    return table


def vc(widths, inputs=784):
    sizes = [inputs, *widths, 1]
    into = [(a + 1) * b for a, b in zip(sizes, sizes[1:], strict=False)]
    w = sum(into)
    mean_depth = sum(sum(into[:i + 1]) for i in range(len(into))) / w
    r = sum(i * k for i, k in enumerate(sizes[1:], start=1))
    return w, mean_depth, r, len(into) + mean_depth * w * math.log2(4 * math.e * r * math.log2(2 * math.e * r))


def need(d, eps, delta=0.05):
    return 8 / eps * (2 * d * math.log(16 * math.e / eps) + math.log(2 / delta))


@pytest.mark.reference
def test_exercise_1_construction():
    text = run("construction.py")
    assert "weights 2n + d = 4,784" in text and "4\\,784" in SOL
    assert "largest training residual 1.4e-06, train 1.000, test on 5-9 against 0-4 0.494" in text
    assert "largest training residual 1.9e-06, train 1.000, test on 5-9 against 0-4 0.498" in text
    assert "$1.4 \\times 10^{-6}$" in SOL and "0.494 and 0.498" in SOL


@pytest.mark.reference
def test_exercise_2_random_draws():
    text = run("random_draws.py")
    table = rows(text)
    accuracies = [r[2] for r in table[:5]]
    assert accuracies == [0.120, 0.088, 0.104, 0.090, 0.099]
    assert "0.120, 0.088, 0.104, 0.090 and 0.099" in SOL
    assert round(statistics.mean(accuracies), 3) == 0.100 and round(statistics.stdev(accuracies), 3) == 0.013
    assert round(math.sqrt(0.09 / 10_000), 3) == 0.003 and round(0.02 / 0.003, 1) == 6.7
    assert min(r[3] for r in table[:5]) == 0.124 and max(r[3] for r in table[:5]) == 0.150
    assert "12.4 to 15.0" in SOL and "[1000] images each" in text


def test_exercise_3_slack():
    slack = 3 * math.sqrt(math.log(40) / 4_000)
    assert round(slack, 4) == 0.0911 and "0.0911" in SOL
    n = 9 * math.log(40) / (2 * 1e-4)
    assert round(n, -3) == 166_000 and round(n / 2_000) == 83 and "166\\,000" in SOL


def test_exercise_4_noise_line():
    p = [0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    measured = [float(line.split()[3]) for line in out("s04_noise").splitlines()[2:]][1:]
    assert 0.82 * (1 - 0.9) + 0.18 * 0.1 == pytest.approx(0.1)
    assert all(abs((0.82 * (1 - 0.9 * q) + 0.18 * q / 10) - (0.82 - 0.72 * q)) < 1e-12 for q in p)
    gaps = [round(0.18 + 0.72 * q - e, 3) for q, e in zip(p, measured, strict=True)]
    assert gaps == [0.055, 0.069, 0.070, 0.067, 0.055, 0.020] and "0.055, 0.069, 0.070, 0.067, 0.055 and 0.020" in SOL


@pytest.mark.reference
def test_exercise_5_ridge_on_validation():
    table = {int(r[0]): r for r in rows(run("ridge_validation.py"))}
    chosen = [table[k][1] for k in (10, 200, 500, 1_000, 2_000, 4_000, 20_000)]
    tuned = [table[k][3] for k in (10, 200, 500, 1_000, 2_000, 4_000, 20_000)]
    plain = [table[k][4] for k in (10, 200, 500, 1_000, 2_000, 4_000, 20_000)]
    assert chosen == [0, 1, 10, 10, 10, 100, 100]
    assert tuned == [0.516, 0.233, 0.215, 0.199, 0.196, 0.205, 0.193]
    assert plain == [0.516, 0.249, 0.276, 0.861, 0.293, 0.234, 0.215]
    assert all(r[3] < r[4] for k, r in table.items() if k > 10)
    assert min(r[3] for k, r in table.items() if k >= 500) == 0.193
    assert max(r[3] for k, r in table.items() if k >= 500) == 0.215
    assert round(0.215 - 0.193, 3) == 0.022 and "2.2 points below" in SOL


@pytest.mark.reference
def test_exercise_6_one_output():
    table = {int(r[0]): r for r in rows(run("one_output.py"))}
    tests = {k: r[2] for k, r in table.items()}
    assert max(tests, key=tests.get) == 1_000 and tests[1_000] == 0.488 and table[1_000][3] == 1421.2
    assert min(v for k, v in tests.items() if k < 1_000) == 0.109 == tests[200] and tests[20_000] == 0.113
    assert "48.8\\,\\%" in SOL and "1\\,421" in SOL and "10.9\\,\\% at 200" in SOL


@pytest.mark.reference
def test_exercise_7_gradient_descent_is_a_ridge():
    table = {int(r[0]): r for r in rows(run("gd_ridge.py"))}
    assert [table[k][1] for k in (10, 1_000, 4_000)] == [1.5, 51.5, 200.1]
    assert all(abs(r[2] - r[3]) <= 0.003 for r in table.values())
    assert table[1_000][2:] == [0.218, 0.217] and round(51.5 / 0.1) == 515 and "500 times stronger" in SOL
    assert 1 - math.exp(-math.log(2)) == pytest.approx(0.5)


@pytest.mark.reference
def test_exercise_8_fitting_order():
    text = run("fitting_order.py")
    assert "135 epochs; 932 labels changed, 1068 not" in text
    table = rows(text)[1:]  # the first line is the count
    assert [r[1] for r in table] == [0.694, 0.829, 0.880, 0.904, 0.960, 0.998, 1.000]
    assert [r[2] for r in table] == [0.040, 0.049, 0.105, 0.275, 0.658, 0.944, 1.000]
    assert round(0.470 - 0.238, 2) == 0.23 and "23 points" in SOL


@pytest.mark.reference
def test_problem_table_is_the_script():
    text = run("bounds.py")
    assert "(16,)        12,577        259,864      1.57e+07  0.997 0.998 0.994  0.992   1.083   1.000  0.907  0.093" \
        in text
    assert "(512,)      402,433     12,841,806      7.75e+08  1.000 1.000 1.000  1.000   1.091   1.000  0.913  0.087" \
        in text
    assert "(512, 512)  665,089     30,708,434      1.85e+09  1.000 1.000 1.000  1.000   1.091   1.000  0.911  0.089" \
        in text
    assert "'(16,)': [600, 600, 600], '(512,)': [148, 141, 148], '(512, 512)': [169, 178, 169]" in text
    # the (512,) network is the one of s06, trained the same way: the same numbers
    assert "network   1.000 1.000 1.000          1.000          1.091   1.000 0.913 0.087" in out("s06_rademacher")


def test_problem_part_1_vc():
    assert vc((16,))[0] == 786 * 16 + 1 == 12_577 and vc((512,))[0] == 786 * 512 + 1 == 402_433
    w, mean_depth, r, d = vc((512,))
    assert round(mean_depth, 4) == 1.9987 and r == 514 and round(d) == 12_841_806
    assert round(math.log2(4 * math.e * r * math.log2(2 * math.e * r)), 3) == 15.965
    w2, mean_depth2, r2, d2 = vc((512, 512))
    assert w2 == 665_089 and round(mean_depth2, 4) == 2.6035 and r2 == 1_539 and round(d2) == 30_708_434
    assert round(d2 / w2, 1) == 46.2 and round(math.log2(4 * math.e * r2 * math.log2(2 * math.e * r2)), 3) == 17.734
    d16 = vc((16,))[3]
    assert f"{need(d16, 1.0):.3g}" == "1.57e+07" and round(need(d16, 1.0) / 60_000) == 261
    assert round(need(d16, 0.1) / 60_000) == 4_210
    assert all(need(d, 1.0) > 2_000 for d in (d16, d, d2))
    assert need(d, 0.5) > need(d, 1.0)


def test_problem_parts_2_and_3():
    assert round(0.992 + 0.091, 3) == 1.083 and round(1.0 + 0.091, 3) == 1.091
    assert round(2_000 / 16) == 125 and round(2_000 / 512) == 4
    assert [round(b / g, 1) for b, g in ((1.083, 0.093), (1.091, 0.087), (1.091, 0.089), (0.569, 0.087))] == \
        [11.6, 12.5, 12.3, 6.5]
    assert round(0.913 - 0.890, 3) == 0.023
    assert round(665_089 / 402_433, 2) == 1.65 and round(30_708_434 / 12_841_806, 2) == 2.39
    assert round(259_864 / 12_577) == 21 and round(30_708_434 / 665_089) == 46
    assert "21 to 46 times the parameter count" in SOL and "11.6 to 12.5 times" in SOL
    assert "65\\,\\% more parameters and a VC bound 2.4 times larger" in TEX
