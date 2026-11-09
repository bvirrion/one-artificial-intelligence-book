"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
V = 800_000 / 0.0311 * 100 / 768
READ_A, READ_B = None, 85 / math.log(4)


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


def test_exercises():
    assert 1e6 * 768 * 4 == 3.072e9 and 16 * 2 * 4 == 128
    t = math.acos(0.9)
    assert round(t, 3) == 0.451 and round(1 - t / math.pi, 3) == 0.856 and round((1 - t / math.pi) ** 12, 3) == 0.156
    t = math.acos(0.5)
    assert round(1 - t / math.pi, 3) == 0.667 and round((1 - t / math.pi) ** 12, 4) == 0.0077
    assert round(1 - (1 - 0.156) ** 2, 3) == 0.288 or round(1 - (1 - 0.1557) ** 2, 3) == 0.287
    assert round(1 - (1 - 0.0077) ** 2, 4) == 0.0153 or round(1 - (1 - 0.00771) ** 2, 4) == 0.0154
    assert round((8 * 14643) ** 0.5) == 342 and round(2 * (8 * 14643) ** 0.5) == 685 and round(121 + 8 * 14643 / 121) == 1089
    assert round(0.762**12, 3) == 0.038 and round(0.038 * 14643, -1) == 560 or round(0.0383 * 14643, -1) == 560
    assert math.cos(math.pi * (1 - 0.762)) > 0.7


def test_memory():
    assert 768 * 4 == 3072 and round(3072 + 12.6 * 4, 1) == 3122.4 and round(100 * 50.4 / 3122.4, 1) == 1.6


def test_reads_and_cores():
    assert round(V / 1e6, 2) == 3.35
    assert round(7 * 3660**0.5) == 423 and round(7 * 14643**0.5) == 847
    b = READ_B
    a = 164 - b * math.log(3660)
    assert round(b, 1) == 61.3 and round(a) == -339
    reads = [round(a + b * math.log(n)) for n in (1e4, 1e6, 1e8)]
    assert reads == [226, 508, 790]
    assert round(100 * 1e4 / V, 2) == 0.30 and round(100 * 1e6 / V, 1) == 29.9 and round(100 * 1e8 / V) == 2986
    assert round(100 * 7 * 1e8**0.5 / V, 2) == 2.09 and round(100 * 7 * 1e6**0.5 / V, 3) == 0.209


def test_price():
    def bill(cores, n, per_vector):
        return 30 * math.ceil(cores) + 5 * n * per_vector / 1e9

    assert round(bill(100 * 1e6 / V, 1e6, 3072)) == 915 and round(bill(100 * 1e8 / V, 1e8, 3072), -2) == 91100
    assert round(bill(0.209, 1e6, 3080), 1) == 45.4 and round(bill(2.09, 1e8, 3080)) == 1630
    assert round(bill(0.015, 1e6, 3122.4), 1) == 45.6 and round(bill(0.024, 1e8, 3122.4)) == 1591
    assert round(V / 100, -2) == 33500
    assert round(100 * 1561 / 1591) == 98
    assert round(19 * (1e8 / 14643) * (math.log(1e8) / math.log(14643)) / 86400, 1) == 2.9


@pytest.mark.reference
def test_scripts():
    out = script("filtered.py")
    assert "0.111" in out and "1.21 results" in out and "recall 0.121" in out and "0.339" in out and "0.598" in out
    out = script("drift.py")
    assert "old queries: answer recall at 10 0.121" in out and "new queries: 0.000" in out and "0.152" in out
    out = script("rerank.py")
    assert "top 1 0.040, top 10 0.138, top 100 0.394" in out and "reranked, top 1 0.087, top 10 0.250" in out
    out = script("select_heuristic.py")
    assert "HNSWIndex  recall at 10 0.981" in out and "Nearest    recall at 10 0.844" in out
    assert "0.966" in out and "0.952" in out and "0.06232" in out
