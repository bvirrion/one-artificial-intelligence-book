"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/05-contamination.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert [min(13, max(8, p)) for p in (6, 10, 40)] == [8, 10, 13]
    assert round(0.05 / 0.1, 2) == 0.5 and round(0.2 * 40) == 8 and round(0.0325 * 400) == 13
    assert round(8 / 13, 2) == 0.62 and "8/13 = 0.62" in SOL
    assert round(23 / 24, 2) == 0.96 and "0.96" in SOL
    assert round(2 * 1.96 * math.sqrt(0.65 * 0.35 / 40), 2) == 0.30


def test_problem_arithmetic():
    assert round(1000 / 6) == 167 and round(11 / 40, 3) == 0.275 and 10 / 40 == 0.25
    assert [round(a / b, 2) for a, b in ((8, 13), (11, 11), (13, 8))] == [0.62, 1.0, 1.62]
    assert round(0.09 / 0.06, 1) == 1.5 and 8 * 0.25 == 2.0 and 5 * 0.25 == 1.25
    assert round(0.295 - 0.070, 3) == 0.225 and round(0.373 - 0.438, 3) == -0.065
    assert round(0.384 - 0.470, 3) == -0.086


@pytest.mark.reference
def test_exercise_scripts():
    out = run("position.py")
    assert "clean pass rate by place in the file 1: 0.5 2: 0.4 3: 0.6 4: 0.3" in out
    assert "leak pass rate by place in the file 1: 0.9 2: 0.6 3: 0.7 4: 0.4" in out
    out = run("shard_size.py")
    assert "leak shards of 2: 200 shards, mean +1.41 nats, p 0.00078" in out
    assert "clean shards of 2: 200 shards, mean +0.46 nats, p 0.095" in out
    out = run("clean_subset.py")
    assert "clean dirty 54 items (4 leaked) score dirty 0.852 clean subset 0.373 all 0.438" in out
    assert "leak dirty 90 items (40 leaked) score dirty 0.767 clean subset 0.384 all 0.470" in out
    out = run("unshuffled.py")
    assert "clean/1 mean -3.51 nats p 1 two-sided p 0.00021" in out
    assert "clean/2 mean -1.66 nats p 0.97 two-sided p 0.061" in out
    assert "clean/3 mean -2.55 nats p 1 two-sided p 0.0046" in out
    out = run("twin_power.py")
    assert "1 twins per item: gap 0.300 [0.125, 0.475] width 0.349" in out
    assert "10 twins per item: gap 0.237 [0.106, 0.369] width 0.264" in out
    out = run("audit.py")
    assert "seed 1: items gained, leaked 40 +8, other 360 +5, all +13 leak share 0.62" in out
    assert "seed 3: items gained, leaked 40 +13, other 360 -5, all +8 leak share 1.62" in out
