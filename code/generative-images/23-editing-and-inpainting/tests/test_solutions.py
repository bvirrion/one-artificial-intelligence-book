"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from s01_partial import SCHEDULE  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_signal_left():
    want = {10: (0.951, 9.40, 4.9), 30: (0.630, 0.659, 1.30), 50: (0.272, 0.080, 0.45),
            70: (0.075, 0.0057, 0.12)}
    for k, (keep, snr, ratio) in want.items():
        ab = float(SCHEDULE.alpha_bar[k])
        assert round(math.sqrt(ab), 3) == keep
        assert math.isclose(ab / (1 - ab), snr, rel_tol=0.01)
        assert math.isclose(1.6 * math.sqrt(ab / (1 - ab)), ratio, rel_tol=0.03)


def test_exercise_2_calls():
    assert 2 * 50 == 100 and 50 + 50 == 100 and 50 + 2 * 50 == 150 and 2 * 100 * 10 == 2000


def test_problem_standard_errors():
    assert round(math.sqrt(0.95 * 0.05 / 64), 3) == 0.027
    assert round(math.sqrt(0.4 * 0.6 / 64), 3) == 0.061
    se = math.hypot(math.sqrt(0.922 * 0.078 / 64), math.sqrt(0.984 * 0.016 / 64))
    assert round(se, 3) == 0.037 and round((0.984 - 0.922) / se, 1) == 1.7


@pytest.mark.reference
def test_exercise_4_edit_from_inverted():
    out = run("edit_from_inverted.py")
    assert "edited at 1.0: new colour 0.531, caption 0.156, change outside 0.013" in out
    assert "edited at 3.0: new colour 1.000, caption 0.438, change outside 0.019" in out
    assert "SDEdit at 0.5       : new colour 0.906, caption 0.312, change outside 0.015" in out


@pytest.mark.reference
def test_exercise_5_invert_once():
    out = run("invert_once.py")
    assert "rebuilt at 1.0: mean error 0.0046" in out and "rebuilt at 3.0: mean error 0.0251" in out


@pytest.mark.reference
def test_exercise_6_wider_hole():
    out = run("wider_hole.py")
    for line in ("margin 2: seam 0.060, steps above 0.1 12.7%, pass rate 0.438",
                 "margin 4: seam 0.030, steps above 0.1 5.3%, pass rate 0.312",
                 "margin 6: seam 0.020, steps above 0.1 2.5%, pass rate 0.312"):
        assert line in out


@pytest.mark.reference
def test_exercise_7_stochastic_sdedit():
    out = run("stochastic_sdedit.py")
    assert "seed 0: new colour 0.969, caption 0.297, change outside 0.027" in out
    assert "spread between seeds 0.0418 per pixel; ancestral against DDIM 0.0436" in out
