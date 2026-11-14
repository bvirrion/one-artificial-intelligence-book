"""Every numerical answer in the solutions file, recomputed. Scripts that load a model are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/13-goodhart-and-eval-gaming.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(0.002 / 0.058, 2) == 0.03 and round(math.sqrt(0.666 * 0.334 / 500), 3) == 0.021
    assert round(math.sqrt(math.log(2_000 / 0.05) / 20_000), 3) == 0.023
    assert round(math.sqrt(math.log(200_000 / 0.05) / 20_000), 3) == 0.028
    assert round(math.log(40_000) / (2 * 0.01**2), -3) == 53_000
    assert round(0.390 / 0.828, 2) == 0.47 and round(0.160 / 0.997, 2) == 0.16


def test_problem_arithmetic():
    assert round(0.897 - 0.167, 3) == 0.730 and round(0.690 - 0.617, 3) == 0.073
    assert round(0.730 - 0.073, 3) == 0.657 and round((0.773 - 0.630) * 100) == 14
    assert round((0.997 - 0.940) * 1000) == 57
    assert "$0.897 - 0.167 = 0.730$" in SOL


def test_numpy_scripts():
    out = run("more_teams.py")
    assert "5 250 +0.035" in out and "20 1000 +0.038" in out and "80 4000 +0.040" in out
    out = run("real_signal.py")
    assert "10 0.588 0.572 0.578" in out and "200 0.651 0.650 0.532" in out
    assert "20 0.611 0.607 0.585" in out and "200 0.693 0.589 0.535" in out


@pytest.mark.reference
def test_model_scripts():
    out = run("one_family.py")
    assert "after 0 steps 0.360 0.050 0.080" in out and "after 64 steps 0.920 0.010 0.120" in out
    out = run("no_demos.py")
    assert "round 1: 45 of 256 samples right; test items right 0.383" in out
    assert "round 3: 167 of 256 samples right; test items right 0.543" in out
    out = run("probe_control.py")
    for line in ("right labels 0.778", "shuffled labels 0.440", "no model 0.822",
                 "before fine-tuning 0.760"):
        assert line in out, line
    out = run("ceiling.py")
    for line in ("suite's format 0.167 [0.129, 0.213] 0.617", "plain 0.897 [0.857, 0.926] 0.690",
                 "64 demonstrations, 256 steps 0.783", "32 demonstrations, 64 steps 0.630",
                 "written right 0.009, probe after block 3 0.778", "short by 0.730"):
        assert line in out, line
