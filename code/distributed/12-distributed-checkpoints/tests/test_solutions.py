"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/12-distributed-checkpoints.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE / "exercises", env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    lines = script("kill_points.py").splitlines()
    assert len(lines) == 7 and all(line.endswith("loads correctly: True") for line in lines)
    assert [line for line in lines if "step 300" in line] == [lines[-1]] and "after  writing COMMIT" in lines[-1]
    assert "rank 0 dies after  writing manifest.json: newest complete step 200" in "\n".join(lines)


def test_exercise_2():
    assert [4 * (2 + 1), 3 * (2 + 2), 2 * (2 + 2), 2 + 4] == [12, 12, 8, 6]
    assert "$4 \\times 3 = 12$" in SOL and "$3 \\times 4 = 12$" in SOL and "$2 \\times 4 = 8$" in SOL and "$2 + 4 = 6$" in SOL
    assert 2 * 4_096 == 8_192 and "8\\,192 gets" in SOL


def test_exercise_3():
    assert 4 * 2 == 8 and 3 * 2 == 6 and "8\\,TB at most" in SOL and "6\\,TB at most, a quarter less" in SOL


@pytest.mark.reference
def test_exercise_4():
    text = script("offbyone.py")
    assert "as written           : weights 08f25e34311b -> 08f25e34311b, loss of step 301 4.788748" in text
    assert "cut one element late : weights 08f25e34311b -> 64254dfffaa9, loss of step 301 6.737777" in text
    assert "64254dfffaa9" in SOL and "6.737777 instead of 4.788748" in SOL


def test_exercise_5():
    assert round(3 * 4 * 7e9 / 1_024 / 1e6) == 82 and "= 82$\\,MB per rank" in SOL


def test_exercise_6():
    text = script("two_commits.py")
    rounds = [(int(n), int(c), what) for n, c, what in re.findall(r"^\s*(\d+) of 20 rounds: COMMIT created by (\d) job; the reader (.*)$",
                                                                     text, re.M)]
    assert sum(n for n, _, _ in rounds) == 20 and all(c == 1 for _, c, _ in rounds)
    allowed = ("loads job 0's 1,000 values", "loads job 1's 1,200 values", "refuses: the bytes are not those the manifest recorded",
               "refuses: the manifest is not the one COMMIT names")
    assert all(what in allowed for _, _, what in rounds)
    assert "Exactly one marker is created in every round" in SOL


def test_exercise_7():
    text = script("dcp_metadata.py")
    assert "model.head.weight: global size (512, 32), torch.float32, 4 chunks" in text
    for r in range(4):
        assert f"offsets ({128 * r}, 0), sizes (128, 32): file __{r}_0.distcp" in text
    assert "43 entries in all" in text and "for 43 entries" in SOL and "$(512, 32)$" in SOL and "0, 128, 256 and 384" in SOL


@pytest.mark.reference
def test_exercise_8():
    text = script("lamb_slices.py")
    for world, naive in ((2, "0.06%"), (3, "1.05%"), (4, "0.61%")):
        assert f"world {world}: ratio per slice differs by {naive}; ratio from partial sums by 2.1e-07" in text
    assert "0.06\\,\\% on two ranks, 1.05\\,\\% on three and 0.61\\,\\% on four" in SOL and "$2.1 \\times 10^{-7}$" in SOL


@pytest.mark.reference
def test_problem():
    text = script("tear.py")
    formula = [float(x) for x in re.findall(r"formula (\S+),", text)]
    simulated = [float(x) for x in re.findall(r"simulated (\S+) \(", text)]
    assert formula == [0.0004, 0.0015, 0.0061, 0.0241] and simulated == [0.0006, 0.0014, 0.0063, 0.0237]
    assert "0.0004, 0.0015, 0.0061 and 0.0241" in SOL and "0.0006, 0.0014, 0.0063 and 0.0237" in SOL
    assert "formula 31.0 min, simulated 31.0 min" in text and "31.0 minutes, and 31.0 simulated" in SOL
    assert "263 failures a month, of which 4.4" in text and "1,052 failures a month, of which 17.5" in text
    assert "263 at 16\\,000 machines and 1\\,052 at 64\\,000" in SOL and "4.4 and 17.5 a month" in SOL
    assert "keep 5 for 1e-9" in text and "keep 3 for 1e-9" in text and "5 at $q = 10^{-2}$ and 3 at $q = 10^{-3}$" in SOL
    m = 5 * 365 * 24 * 3600
    assert round(16_000 * 30 * 86_400 / m) == 263 and round(60 + 3_600 / 2) / 60 == 31.0
    assert math.ceil(math.log(1e-9) / math.log(1e-2)) == 5 and math.ceil(math.log(1e-9) / math.log(1e-3)) == 3
