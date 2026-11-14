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
SOL = " ".join((ROOT / "parts/evaluation/solutions/15-eval-infrastructure-at-scale.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(13.6 / 32.6, 2) == 0.42 and round(math.sqrt(0.62 * 0.38 / 50), 3) == 0.069
    assert round(0.620 - 0.514, 3) == 0.106 and round(0.106 / 0.069, 1) == 1.5
    assert round(0.134 / 0.042, 1) == 3.2 and round(math.sqrt(10), 2) == 3.16
    assert "0.42 of the time one takes" in SOL


def test_problem_arithmetic():
    shares = {1: 114, 2: 63, 3: 46, 4: 37, 6: 29, 12: 20}
    assert max(k for k, v in shares.items() if v <= 40) == 12
    assert min(k for k, v in shares.items() if v <= 40) == 4
    assert 4 * 50 == 200 and 40 * 50 == 2000


def test_sentinel_scripts():
    out = run("fixed_sentinel.py")
    assert "four_checks null 0.25 oracle 0.25" in out
    assert "fixed_checks null 0.75 oracle 1.00" in out
    out = run("babble.py")
    assert "exact null 0.00 oracle 1.00 babble 0.00" in out
    assert "contains null 0.00 oracle 1.00 babble 1.00" in out


@pytest.mark.reference
def test_model_scripts():
    out = run("rerun_append.py")
    assert "cell records 62, items recorded twice 12, mean 0.629" in out
    out = run("bridge.py")
    for line in ("after - before 0.060 [0.022, 0.098]", "checkpoint 500: old version 0.92 new "
                 "version 0.92", "checkpoint 600: old version 0.90 new version 0.94",
                 "checkpoint 700: old version 0.94 new version 0.96"):
        assert line in out, line
    out = run("planted.py")
    for line in ("800 0.393 [0.372, 0.414] 0.365 [0.298, 0.432]",
                 "700 0.369 [0.348, 0.390] 0.380 [0.313, 0.447]",
                 "900 0.378 [0.356, 0.399] 0.375 [0.308, 0.442]",
                 "800, noise 0.15 0.341 [0.320, 0.361] 0.370 [0.303, 0.437]",
                 "800, noise 0.30 0.197 [0.180, 0.214] 0.210 [0.153, 0.267]"):
        assert line in out, line
