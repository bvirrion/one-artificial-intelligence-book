"""Every numerical answer in the solutions file: arithmetic here, exercise runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_decays_and_shares():
    assert [round(2 ** (-1 / h), 5) for h in (25, 400, 1600)] == [0.97265, 0.99827, 0.99957]
    assert round(2 ** (-3000 / 1600), 2) == 0.27 and round(2 ** (-7.5), 4) == 0.0055


def test_exercise_3_draws():
    per = 3000 * 128 / 7125
    assert round(per, 1) == 53.9
    assert [round(c * per) for c in (1, 4, 16, 64)] == [54, 216, 862, 3449]


def test_problem_compute():
    assert round(1.73e11 * 1e5 / 2.35e13, -1) == 740


@pytest.mark.reference
def test_exercise_4_ema_over_time():
    text = run("ema_over_time.py")
    assert "step   500: raw 207.6, EMA 100 239.9" in text
    assert "step 2,500: raw  72.4, EMA 100  58.5" in text


@pytest.mark.reference
def test_exercise_5_hash_collisions():
    text = run("hash_collisions.py")
    assert "2,915" in text and "22,266" in text and "4,970" in text and "58,065" in text


@pytest.mark.reference
def test_exercise_6_ddp_steps():
    text = run("ddp_steps.py")
    assert "2.3e-10" in text and "8.0e-05" in text and "1.2e-03" in text


@pytest.mark.reference
def test_exercise_7_snapshot_average():
    text = run("snapshot_average.py")
    assert "FID  61.1" in text and "FID  72.9" in text
