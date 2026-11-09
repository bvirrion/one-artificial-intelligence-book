"""Every number in chapter 16's solutions that does not depend on the machine, recomputed; the reference tests run
the exact exercise scripts and check what they print. ex4-ex7 and the problem run the engine and are measured: their
solutions are checked for the verdicts they state only, against the run recorded in the chapter's brief."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/16-project-a-small-serving-engine.tex").read_text(encoding="utf8")
               .split())


def test_exercise_2_arithmetic():
    block = 4 * 2 * 16 * 128 * 4  # BASE: 4 layers, keys and values, 16 positions, width 128, float32
    assert block == 64 * 1024 and 2048 // 16 == 128 and 128 * block == 8 * 2**20 and 2048 * block == 2**30 // 8
    big = 32 * 2 * 16 * 4096 * 2
    assert big == 8192 * 1024 and 2048 * big == 16 * 2**30 and 8 * 128 == 1024
    assert "64\\,KiB" in SOL and "8\\,192\\,KiB a block" in SOL and "16\\,GiB" in SOL


def test_exercise_1_and_3_arithmetic():
    assert round(6.64 / 0.3e-3 / 1000) == 22 and "about 22\\,kB a second" in SOL
    assert round(866620 / 719366 - 1, 3) == 0.205 and 8 * 115 == 920 and 2048 // 128 == 16
    assert 63 + 1645 + 38 == 1746 and "none of the 1\\,746" in SOL


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_1_reference():
    out = run("ex1_wire.py")
    assert "3.78 bytes per prompt token as text, 4 as int32" in out and "6.64 bytes" in out
    assert "client side: 3.79" in out and "0.14 MB of requests, 0.10 MB of tokens" in out and "14350 tokens" in out


@pytest.mark.reference
def test_exercise_2_reference():
    out = run("ex2_memory.py")
    assert "64 KiB a block; a 2,048-token request 128 blocks,     8.0 MiB; the pool   0.125 GiB" in out
    assert "8192 KiB a block" in out and "1024.0 MiB" in out and "16.000 GiB" in out and "1024 blocks" in out


@pytest.mark.reference
def test_exercise_3_reference():
    out = run("ex3_reserve.py")
    assert "block-steps reserved 866,620, used 719,366; reserving holds 20.5% more" in out
    assert "the largest request reserves 115 blocks; 8 slots of it would hold 920" in out


@pytest.mark.reference
def test_exercise_8_reference():
    out = run("ex8_full_hits.py")
    assert "63 requests: some block cached    60, prompt on a block boundary    5, every block cached 0" in out
    assert "1645 requests: some block cached  1642, prompt on a block boundary  117, every block cached 0" in out
    assert "38 requests: some block cached    37, prompt on a block boundary    3, every block cached 0" in out


RUNS = (ROOT / "sources/inference/16-project-a-small-serving-engine.md").read_text(encoding="utf8")


def test_measured_verdicts_match_the_recorded_runs():
    """ex4-ex7 and the problem: the solutions' tables are the brief's recorded runs, and their verdicts follow."""
    assert "    0        100%       78/152          100%     171 ms" in RUNS and "78 of 152 & 100\\,\\%" in SOL
    assert "   32        100%       36/152           25%    5369 ms" in RUNS and "5\\,369\\,ms" in SOL
    assert "fifo          1        24        4     49 ms   1862 ms   65%" in RUNS and "only 65\\,\\% do" in SOL
    assert "with its cache       34 ms    228 ms  100%         7.3    1200" in RUNS and "7.3\\,s" in SOL
    assert "chat_trace rate 6, 2.80 requests a second" in RUNS and "rate 6: 2.80 requests a second" in SOL
    assert "   7       3.38        6  97.0%  [94.6%, 99.0%]" in RUNS and "94.6 to 99.0" in SOL
    assert round(3.38 * 20 * 3) == 203 and "about 200 requests a rate" in SOL
    assert round(1500 / 32) == 47 and "47 steps" in SOL
