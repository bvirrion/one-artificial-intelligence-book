"""Every number in chapter 10's solutions that does not depend on the machine, recomputed; the reference tests run the
exercise scripts and check what they print that is not a time (all but ex8 are exact)."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lab.trace import lengths

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercise_1_bytes():
    per = 2 * 32 * 4096 * 2
    assert per == 524_288 and 4096 * per == 2**31 and int(40e9 // 2**31) == 18
    assert int(40e9 / per) == 76_293 and round(28.6 * 16) == 458 and int(76_293 / 458) == 166 and 166 // 18 == 9


def test_exercise_2_free_list():
    free = [9, 3, 4]
    assert [free.pop() for _ in range(math.ceil(40 / 16))] == [4, 3, 9] and free == []


def test_exercise_3_empty_rows():
    assert [(b - 1) / 2 for b in (16, 64, 256)] == [7.5, 31.5, 127.5]
    final = np.array(lengths(1000, "chat", seed=1, block=2048)).sum(axis=1)
    assert round(100 * np.mean(final < 256)) == 28


def test_exercise_4_heads():
    assert 524_288 // 4 == 131_072 and round(672.3 / 193.1, 1) == 3.5 and round(209.6 / 58.1, 1) == 3.6
    assert round(125.2 / 77.0, 1) == 1.6 and round(162.7 / 85.6, 1) == 1.9


def test_exercise_6_prediction():
    assert round(4096 / 28.60) == 143 and round(100 * 4096 / 28.60, -1) == 14_320


def test_exercise_8_copy_bytes():
    per = 2 * 2 * 4 * 128 * 4
    assert per == 8192 and round(per / 23.2e9 * 1e6, 2) == 0.35 and round(per / 10.4e9 * 1e6, 2) == 0.79


def test_problem_arithmetic():
    assert 64 * 2048 * 4096 == 512 * 2**20 and 64 * 1024 * 4096 == 256 * 2**20
    assert round(1987 * 16 * 4096 / 2**20) == 124 and round(64 * 397.6 * 4096 / 2**20) == 99
    assert [round(math.sqrt(2 * c * 396.3 / 4096), 1) for c in (4, 4096, 65536)] == [0.9, 28.2, 112.6]
    assert round(16**2 * 4096 / (2 * 396.3)) == 1323 and round(1323 / 4096, 2) == 0.32
    assert 64 * 2048 * 524_288 == 64 * 2**30 and 64 * 2**30 > (80e9 - 2 * 6.7e9)
    assert round(124 * 128 / 1024, 1) == 15.5 and round(math.sqrt(128)) == 11


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_gqa.py", " 8 KV heads, 131,072 bytes per token, paged:  672.3 in flight,   6505 tokens/s,   77.0 s"),
    ("ex5_position.py", "same: False"),
    ("ex5_position.py", "tokens 16-31 of the second prompt found in the cache: block 0"),
    ("ex6_leak.py", "predicted dry after 143 leaks, about request 14,320"),
    ("ex6_leak.py", "first failure at request 14,057 on average, from 12,835 to 15,633 over 20 seeds"),
    ("ex7_evict_order.py", "   64 blocks: LRU, head last 17.0%, LRU, head first 9.4%, FIFO 12.3%"),
    ("ex8_copy.py", "the gather copies 4,096 bytes per token"),
    ("pb_pool.py", "4. 99th percentile of the 64 requests' blocks of 16: 1987, 124 MiB (mean 1616)"),
    ("pb_pool.py", "5. c = 65,536 bytes: best block 122"),
    ("pb_pool.py", "6. a block of 16 is best when c is about 1,323 bytes"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True,
                         cwd=EXERCISES.parent).stdout
    assert printed in out
