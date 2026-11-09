"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/06-keeping-workers-consistent.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def shares(n, p):
    order = list(range(n)) + list(range((-n) % p))
    return [order[r::p] for r in range(p)]


def test_exercise_1():
    assert shares(10, 3) == [[0, 3, 6, 9], [1, 4, 7, 0], [2, 5, 8, 1]]
    assert shares(10, 7)[3] == [3, 0] and shares(10, 7)[6] == [6, 3] and len(shares(10, 7)[0]) == 2
    assert "rank 1 gets 1, 4, 7, 0" in SOL and "rank 6 gets 6, 3" in SOL


def test_exercise_2_and_3():
    assert round((1 - 3e-3 * 0.01) ** 300, 2) == 0.99 and "\\approx 0.99$" in SOL
    assert round(0.25 / 6 * 100) == 4 and round(0.25 / 2_000 * 100, 2) == 0.01 and 0.25 / 100 * 100 == 0.25


def test_exercise_4():
    text = script("dropout_batch.py")
    assert re.findall(r"ratio (\S+)", text) == ["1.01", "1.13", "1.09", "1.06"] and "1.01, 1.13, 1.09 and 1.06" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_5():
    text = script("epochs.py")
    v = [float(x) for x in re.findall(r"loss (\d\.\d+)", text)]
    assert v == [9.1782, 8.7942, 9.1268, 8.8565] and "8 different batches" in text and "320 different batches" in text
    assert (round(v[0] - v[1], 2), round(v[2] - v[3], 2)) == (0.38, 0.27) and "costs 0.38 and 0.27" in SOL
    assert (round(v[0] - v[2], 2), round(v[3] - v[1], 2)) == (0.05, 0.06) and "by 0.05 and 0.06" in SOL


def test_exercise_6():
    text = script("hash_order.py")
    assert "6 different orders; the most common appears 3 times in 16" in text
    counts = {}
    for order in re.findall(r": (\w+,\w+,\w+)", text):
        counts[order] = counts.get(order, 0) + 1
    assert sorted(counts.values()) == [2, 2, 3, 3, 3, 3] and "four of them three times each and two twice" in SOL
    assert abs(6 * (1 / 6) ** 4 - 1 / 216) < 1e-15 and "6 \\cdot (1/6)^4 = 1/216" in SOL


def test_exercise_7():
    text = script("check_cost.py")
    sums = re.findall(r"(\d\.\d{15})\s+([0-9a-f]{12})", text)
    assert [s for s, _ in sums].count("8.726469044573605") == 3 and len({d for _, d in sums}) == 4
    assert "$8.726469044573605$" in SOL


def test_exercise_8():
    text = script("buffer_choices.py")
    for phrase in ("own        statistics: validation loss 0.043763 to 0.046944", "rank 0's   statistics: validation loss 0.046944",
                   "averaged   statistics: validation loss 0.043819", "recomputed statistics: validation loss 0.043807"):
        assert phrase in text
    assert round(0.043819 - 0.043807, 6) == 1.2e-5 and "$1.2 \\times 10^{-5}$" in SOL


def test_problem():
    text = script("padded_metric.py")
    rows = {int(r[0]): (int(r[1]), float(r[3]), float(r[4])) for r in re.findall(r"^\s+(\d)\s+(\d)\s+(\S+)\s+(\S+)\s+(\S+)$", text, re.M)}
    assert all(abs(b - f) < 1e-4 for _, b, f in rows.values())
    assert rows[3][1] == rows[4][1] == rows[6][1] == -0.0929 and rows[7][1] == 0.0085 and rows[8][1] == -0.0303
    assert round(2 / 12 * (4.435 - 4.9952), 3) == -0.093 and "$-0.0929$" in SOL
    assert "bias 0.5443; standard error of the mean of ten 0.6721" in text and "0.5443, against a standard error of 0.6721" in SOL
    big = re.findall(r"bias ([+-]\d\.\d+), standard error (\d\.\d+)", text)
    assert [b for b, _ in big] == ["+0.00039", "+0.00054", "+0.00033", "-0.00095"] and {s for _, s in big} == {"0.03615"}
    assert all(0.03615 / abs(float(b)) > 35 for b, _ in big) and "forty times smaller or more" in SOL
    assert round((4.9952 - 10.4) / 9, 2) == -0.60 and (-1_000) % 64 == 24 and round(0.01 * 1_024 / 24, 2) == 0.43
