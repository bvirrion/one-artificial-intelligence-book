"""Every number in chapter 15's solutions that does not depend on the machine, recomputed; the reference tests run
the exercise scripts and check what they print (exact, except ex6, a measured time, checked for its order only)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/15-autoscaling-and-capacity.tex").read_text(encoding="utf8")
               .split())


def test_exercise_3_arithmetic():
    assert [round(k / (k + 1), 3) for k in (1, 4, 9)] == [0.5, 0.8, 0.9]
    waits = [1000 * (100 / (n * 25)) / (25 - 100 / n) for n in (5, 6, 7, 8)]
    assert [round(w, 1) for w in waits] == [160.0, 80.0, 53.3, 40.0] and "53.3\\,ms" in SOL


def test_problem_arithmetic():
    assert round(316 / 202 - 1, 2) == 0.56
    assert 19 * 24 == 456 and 416 - 324 == 92 and round(69.1 / 8, 1) == 8.6
    assert "adds 56\\,\\% to the bill" in SOL and "456 hours a day" in SOL and "adds 92 hours" in SOL
    assert round((0.497 - 0.024) / 0.497, 2) == 0.95 and "about 95\\,\\%" in SOL
    assert round(6.02 / 3.69 - 1, 2) == 0.63 and "63\\,\\% more" in SOL
    assert round(1658 / 2089 - 1, 2) == -0.21 and "21\\,\\% cheaper" in SOL


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_1_reference():
    out = run("ex1_no_bursts.py")
    assert "  5        0%  smooth           0.024%   1202           0.004%   1208" in out
    assert " 60        0%  bursts           3.182%   1137           1.141%   1194" in out
    assert " 60        0%  smooth           2.167%   1149           0.024%   1208" in out
    assert "0.024\\,\\% of the demand above capacity instead of 0.497" in SOL


@pytest.mark.reference
def test_exercise_2_reference():
    out = run("ex2_target.py")
    assert "             20  0.98%         0.442          1.84" in out
    assert "             28  5.76%         1.355          1.56" in out
    assert "20 & 0.98\\,\\% & 0.442\\,s & 1.84" in SOL


@pytest.mark.reference
def test_exercise_4_reference():
    out = run("ex4_period.py")
    assert "         1            0.0%          34.7%       183          1.89" in out
    assert "        60            0.0%          36.2%        35          1.93" in out
    assert "34.7\\,\\% late with 183 launches" in SOL


@pytest.mark.reference
def test_exercise_5_reference():
    out = run("ex5_hold.py")
    assert "     120  31.0%       111          7.93" in out and "     180   4.0%        18          3.69" in out
    assert "     900   4.0%        15          6.02" in out and "18 launches and 3.69 worker-hours" in SOL


def test_exercise_6_quotes_measured_times():
    assert "the port opens 1.18\\,s after the launch for BASE and the first answer comes at 1.20\\,s" in SOL


@pytest.mark.reference
def test_exercise_6_order():
    rows = [line.split() for line in run("ex6_port_open.py").splitlines()[1:]]
    for _, port, answer in rows:
        assert float(port) <= float(answer)
    assert float(rows[1][2]) - float(rows[1][1]) > float(rows[0][2]) - float(rows[0][1])  # wider window, bigger


@pytest.mark.reference
def test_exercise_7_reference():
    out = run("ex7_stopped_pool.py")
    assert "      25%        5%     8                        1658              0.20%  0.32%" in out
    assert "       0%        0%    12                        1265              0.13%  0.21%" in out
    assert "25\\,\\% & 5\\,\\% & 8 & 1\\,658" in SOL


@pytest.mark.reference
def test_exercise_8_reference():
    out = run("ex8_surprise.py")
    assert "     1.3        0.21%          2690             0.52%" in out
    assert "     1.6        0.20%          3298             0.84%" in out
    assert "1.6 & 0.20\\,\\% & 3\\,298 & 0.84\\,\\%" in SOL


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_fleet_day.py")
    assert "   6.50/s  p99 0.335 s  slots used 58%" in out and "   6.75/s  p99 0.647 s  slots used 62%" in out
    assert "mean 43.2 requests a second, peak minute 69.1; workers needed: mean 7.2, peak 11.5" in out
    assert "  reactive, lag 5                   202 h  above 0.05%" in out
    assert "  plan: 416 h, above 0.01%;  fixed 12: 288 h, above 7.15%" in out
    assert "  need rounded down - 2   9-9 workers; model above 21.88%; late  0.00%, p99 0.135 s" in out
    assert "  need rounded down - 3   8-8 workers; model above 30.56%; late 10.82%, p99 1.018 s" in out
    assert "only 8 workers, 8.6 requests a second each, make 10.82\\,\\% late" in SOL
