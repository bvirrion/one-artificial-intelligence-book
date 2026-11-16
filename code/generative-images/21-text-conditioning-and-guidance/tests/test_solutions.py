"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.scenes import encode_captions  # noqa: E402
from s02_text_model import LENGTH  # noqa: E402
from s04_train import SCHEDULE  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_2_cost():
    assert 100 * 2.6 == 260 and 2 * 100 * 2.6 == 520


def test_exercise_3_keys():
    _, mask = encode_captions(["a small red disc at the top left"], LENGTH)
    assert 1 + LENGTH == 13 and 1 + int(mask.sum()) == 9


def test_exercise_6_factor_at_the_noisiest_step():
    ab = float(SCHEDULE.alpha_bar[-1])
    assert 1e-5 < ab < 3e-5
    assert 200 < math.sqrt(1 - ab) / math.sqrt(ab) < 240


@pytest.mark.reference
def test_exercise_4_scale_ends():
    out = run("scale_ends.py")
    assert "scale 1.0: largest difference 5.96e-08" in out
    assert "scale 0.0: largest difference 0.00e+00" in out
    assert "mean size 0.1038, against 0.7009 for the prediction" in out
    assert round(9 * 0.1038, 2) == 0.93 and round(2 * 0.1038 / 0.7009, 1) == 0.3


@pytest.mark.reference
def test_exercise_5_static_clip():
    out = run("static_clip.py")
    for line in ("none    : all 0.109, place 0.469, values beyond [-1, 1] 0.080",
                 "static  : all 0.125, place 0.484, values beyond [-1, 1] 0.000",
                 "dynamic : all 0.062, place 0.422, values beyond [-1, 1] 0.002"):
        assert line in out


@pytest.mark.reference
def test_exercise_7_by_caption_kind():
    out = run("by_caption_kind.py")
    for line in ("scale  1.0, one object  ( 98): colour 0.939, shape 0.224, place 0.806, all 0.214",
                 "scale  1.0, two objects (102): colour 0.490, shape 0.020, place 0.225, all 0.000",
                 "scale  3.0, one object  ( 98): colour 0.990, shape 0.286, place 0.980, all 0.265",
                 "scale  3.0, two objects (102): colour 0.578, shape 0.020, place 0.294, all 0.000",
                 "scale 10.0, one object  ( 98): colour 1.000, shape 0.367, place 0.949, all 0.337",
                 "scale 10.0, two objects (102): colour 0.510, shape 0.029, place 0.235, all 0.000"):
        assert line in out


def test_problem_interval():
    se = math.sqrt(0.165 * 0.835 / 200)
    assert round(se, 3) == 0.026
    assert (round(0.165 - 1.96 * se, 3), round(0.165 + 1.96 * se, 3)) == (0.114, 0.216)
