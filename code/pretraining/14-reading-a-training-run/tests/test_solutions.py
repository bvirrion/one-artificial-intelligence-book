"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/14-reading-a-training-run.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def test_arithmetic():
    assert 40 * 20 * 10**6 == 800 * 10**6 and 3 * 200 * 20 == 12_000 and 12_000 // 100 == 120
    assert round(0.0006 * 0.99 / 0.01, 3) == 0.059 and round(0.0006 * 0.999 / 0.001, 1) == 0.6
    assert round(0.0989 * 4, 4) == 0.3956 and round(0.3956 / 8, 3) == 0.049 and round((2 * 0.093 / 0.01) ** 2) == 346
    for text in ("800\\,MB", "$0.0006 \\times 99 = 0.059$", "$0.3956/8 = 0.049$", "$n = 346$"):
        assert text in SOL, text


def test_problem_arithmetic():
    tops = [5.228, 4.419, 4.152, 4.009, 3.922, 3.844, 3.770, 3.716, 3.639, 3.594]
    means = [5.252, 4.542, 4.293, 4.093, 3.968, 3.918, 3.874, 3.873, 3.897, 3.884]
    gaps = [round(m - t, 3) for m, t in zip(means, tops, strict=True)]
    assert gaps == [0.024, 0.123, 0.141, 0.084, 0.046, 0.074, 0.104, 0.157, 0.258, 0.290]
    assert round(3.770 - 3.594, 2) == 0.18 and round((3.884 - 3.594) / (3.594 - 3.463), 2) == 2.21
    assert round((11e-3 - 1.9e-3) / (1.9e-3 - 1.6e-3), 2) == 30.33 and round((9.5e-3 - 4.6e-3) / (14e-3 - 9.5e-3), 2) == 1.09
    recipe = 8e-4 + 3.6e-3 * (1 + __import__("math").cos(__import__("math").pi * 900 / 950))
    assert round(recipe, 6) == 0.000849 and round(11 / 1.75) == 6 and round(11 / 1.75 * recipe, 4) == 0.0053
    for text in ("0.024, 0.123, 0.141, 0.084, 0.046, 0.074, 0.104, 0.157, 0.258 and 0.290", "4.78 and 30.33 widths",
                 "$11/1.75 \\approx 6$", "$8.5 \\times 10^{-4}$", "falls by 0.18"):
        assert text in SOL, text


def test_ratio_rule_and_band_arithmetic():
    assert "the median over the phase of each update's $k$" in SOL
    assert [round(2 / (n + 1), 3) for n in (2, 3, 5, 9)] == [0.667, 0.5, 0.333, 0.2]
    assert round((1516 - 694) / 400, 1) == 2.1


@pytest.mark.reference
def test_exercise_runs():
    out = run('ratio_rule.py')
    for row in (
            '   1-50    4.08e-03     0.023  6.91e-02       0.464',
            ' 251-500   6.12e-03     0.094  1.34e-02       0.209',
            ' 751-1000  1.11e-03     0.161  2.69e-03       0.380',
    ):
        assert row in out, row
    out = run('hooks_eval.py')
    for row in (
            '   100               1.624                                 1.640',
            '   300               2.795                                 2.782',
            '   600               2.458                                 2.435',
            'same weights in both runs: True',
    ):
        assert row in out, row
    out = run('band_seeds.py')
    for row in (
            '2                                      0.797             0.667',
            '3                                      0.697             0.500',
            '5                                      0.357             0.333',
            '9                                      0.200             0.200',
    ):
        assert row in out, row
    out = run('detect.py')
    for row in (
            'factor 1                                               0.87                 0             0.76                 0',
            'factor 20                                              1.13                24             1.01                 1',
            'factor 40                                              1.86               352             1.52                71',
    ):
        assert row in out, row
    out = run('mystery.py')
    for row in (
            '   1-100      5.252  4.971-5.228    0.406  0.428-0.493  3.6e-02  3.4e-02-4.5e-02',
            ' 301-400      4.093  3.905-4.009    0.442  0.411-0.434  4.6e-03  9.5e-03-1.4e-02',
            ' 601-700      3.874  3.641-3.770    0.483  0.470-0.593  1.5e-03  6.2e-03-7.6e-03',
            ' 901-1000     3.884  3.463-3.594    0.511  0.612-0.759  1.1e-02  1.6e-03-1.9e-03',
    ):
        assert row in out, row
    out = run("buffer.py")  # resident memory: the shape, not the digits
    detached, buffer, number = ([int(v) for v in line.split()[-3:]] for line in out.splitlines()[1:4])
    assert detached[2] - detached[0] > 600 and buffer[2] - buffer[0] < 20 and number[2] - number[0] < 20
