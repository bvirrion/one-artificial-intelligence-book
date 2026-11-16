"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_2_counts():
    assert 4 * (64 + 64) == 512 and 64 * 64 == 4096 and 512 / 4096 == 0.125
    assert round(136_000 / 337_699, 2) == 0.40


def test_exercise_3_latent_size():
    assert 512 // 8 == 64 and 512 // 2**3 == 64  # three stride-2 layers


@pytest.mark.reference
def test_exercise_4_layout_only():
    out = run("layout_only.py")
    assert "no caption: 64 of 64 samples have the map's number of objects, 40 its shapes too" in out
    assert "['blue', 'cyan', 'green', 'purple', 'red', 'yellow']" in out


@pytest.mark.reference
def test_exercise_5_join_gradients():
    out = run("join_gradients.py")
    assert "joins        : largest gradient 1.35e-03" in out
    for part in ("hint         ", "copied blocks", "frozen model "):
        assert f"{part}: largest gradient 0.00e+00" in out


@pytest.mark.reference
def test_exercise_6_word_only():
    out = run("word_only.py")
    assert "new word only     : teal asked 0.219 | other colours: teal 0.000, right 1.000" in out


@pytest.mark.reference
def test_exercise_7_rank_and_prior():
    out = run("rank_prior.py")
    for line in ("rank  1, prior 0.0: teal asked 0.719 | other colours: teal 0.125, right 0.594",
                 "rank  4, prior 1.0: teal asked 0.906 | other colours: teal 0.000, right 0.969",
                 "rank 16, prior 0.0: teal asked 0.969 | other colours: teal 0.281, right 0.281",
                 "rank 16, prior 1.0: teal asked 0.906 | other colours: teal 0.000, right 1.000"):
        assert line in out
