"""Every number in chapter 11's solutions that does not depend on the machine, recomputed; the numbers taken from a
measured output are checked against that output; the reference tests run the exercise scripts and check what they
print that is not a time (all but ex8 and the engine half of pb_contract are exact)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join((HERE.parents[2] / "parts/inference/solutions/11-scheduling-and-fairness.tex").read_text(
    encoding="utf8").split())


def test_exercise_1_charges():
    a, b = 96 + 2 * 12.127, 15.976 + 2 * 16.420
    assert round(a, 1) == 120.3 and round(b, 1) == 48.8 and round(a / b, 2) == 2.46 and round(71 / 29, 2) == 2.45
    assert round(100 * (a / b) / (1 + a / b)) == 71


def test_exercise_2_bucket_bound():
    accepted = 4000 + 4000 * 20
    assert accepted == 84_000 and 131_807 - accepted == 47_807 and round(100 * 47_807 / 131_807, 1) == 36.3
    assert round(100 * 448 / 1219, 1) == 36.8


def test_exercise_3_from_the_captured_stall():
    out = (HERE / "outputs" / "s12_prefill_stall.txt").read_text(encoding="utf8")
    alone = float(re.search(r"no prefill: ([\d.]+) ms", out).group(1))
    whole = float(re.search(r"\n\s+112\s+([\d.]+) ms", out).group(1))
    c16 = float(re.search(r"\n\s+16\s+([\d.]+) ms", out).group(1))
    for value in (alone, whole, c16):
        assert f"{value:.2f}\\,ms" in SOL
    assert f"{whole - alone:.2f}" in SOL and f"{7 * (c16 - alone):.1f}" in SOL and f"{c16 - alone:.2f}" in SOL
    assert f"{7 * c16:.1f}" in SOL


def test_exercise_6_gpu():
    kv = 2000 * 524_288
    assert round(kv / 1e9, 2) == 1.05 and round(2 * kv / 32e9 * 1000) == 66
    assert round(2 * 6.7e9 * 2000 / (0.5 * 312e12) * 1000) == 172
    assert round(100 * kv / 1e9) == 105 and round(100 * kv / 2**30) == 98


def test_problem_arithmetic():
    row = 0.2018e-3 + 1.391e-3 / 8
    a = 1.391e-3 + 0.0743e-3 * 96 + (12.127 - 1) * row
    b = 1.391e-3 + 0.0743e-3 * 15.976 + (16.420 - 1) * row
    assert round(1000 * row, 3) == 0.376 and round(1000 * a, 2) == 12.70 and round(1000 * b, 2) == 8.37
    x = 1 / (a / 120.25 + b / 48.82)
    assert round(x) == 3609 and round(x / 120.25, 1) == 30.0 and round(x / 48.82, 1) == 73.9
    assert round(100 * 73.9 / (30.0 + 73.9)) == 71 and round(20 * 48.82) == 976 and round(2048 / 9466 * 1000) == 216
    assert round(216 + 12.7 + 3.2) == 232


def test_exercise_4_bound():
    assert 2 * max(1 * 96, 2 * 8 * 128) == 4096 and round(4096 / 308) == 13


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_bound.py", "both tenants wait at 2869 of 3268 admissions, from 0.02 s to 27.37 s"),
    ("ex4_bound.py", "largest difference over an interval: 308 weighted tokens"),
    ("ex4_bound.py", "= 2 max(1 x 96, 2 x 1024) = 4,096"),
    ("ex4_bound.py", "service in the period: A 98,842, B 98,642"),
    ("ex5_weighted.py", "strict              1%                  57.9              37.2          218     639           75.1"),
    ("ex5_weighted.py", "VTC 1:4            20%                  33.8              21.3         4622    8777           75.1"),
    ("ex5_weighted.py", "VTC 1:1            36%                   0.3               0.0        10548   15322           75.1"),
    ("ex7_aging.py", "first come: end-to-end p50 333 ms, longest wait 825 ms"),
    ("ex7_aging.py", "  0.0                   0.03                  208      1656               1708"),
    ("ex7_aging.py", "  0.0                    0.1                  239      1182               1054"),
    ("ex7_aging.py", "  0.0                    1.0                  327       993                826"),
    ("ex7_aging.py", "  1.0                    0.3                  252      1516               3692"),
    ("pb_contract.py", "1. A: prompt 96.0, output 12.1: 12.70 ms of engine, 120.3 weighted, 9,466 weighted tokens/s"),
    ("pb_contract.py", "1. B: prompt 16.0, output 16.4: 8.37 ms of engine, 48.8 weighted, 5,832 weighted tokens/s"),
    ("pb_contract.py", "3. both backlogged: 3,609 weighted tokens/s each, 30.0 of A's requests and 73.9 of B's"),
    ("pb_contract.py", "it takes 16.7% of the engine and A gets the rest, 7,881/s"),
    ("pb_contract.py", "5. counter gap at most U = 2,048: 216 ms of A's service at its full rate"),
    ("pb_contract.py", "6. worst-case TTFT for B: 216 + slot 12.7 + prefill 3.2 = 232 ms"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True,
                         cwd=EXERCISES.parent).stdout
    assert printed in out
