"""The numbers the solutions quote, recomputed by their scripts (all load cached models or
fit new ones, so they are marked `reference`), and the hand computations."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))
sys.path.insert(0, str(HERE / "steps"))
import protein  # noqa: E402


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("single.py", ("one sequence: model 0.10 at L/5; nearest in the chain 0.11; a random pair 0.05",)),
    ("indirect.py", ("MI with APC : 167 of 320 top pairs not in contact, 36 of them two contacts",
                     "pseudolikelihood: 129 of 320 top pairs not in contact, 29 of them two")),
    ("start.py", ("start mds : 7 mirror images in 10 runs",
                  "start random: 20 mirror images in 50 runs")),
    ("real.py", ("1ENH: 54 residues, radius 10.1 A, contacts per residue 0.37, i to i+4 within 6.5 A 66%",
                 "1SHG: 57 residues, radius 9.6 A, contacts per residue 2.26, i to i+4 within 6.5 A 8%",
                 "generated, 64 residues: radius 11.9 A, contacts per residue 1.33, i to i+4 within "
                 "6.5 A 11%")),
    ("calibrate.py", ("calibrated at all four, depth 1,000: mean pLDDT 44.1, mean lDDT 44.0",
                      "calibrated at all four, depth 30: mean pLDDT 37.5, mean lDDT 38.4")),
]


def test_hand_computations():
    assert sum(64 - g for g in range(6, 64)) == 1711 and f"{151 / 1711:.3f}" == "0.088"
    assert "$151 / 1\\,711 = 0.088$" in SOL
    t = np.array([[0, 0, 0], [3.8, 0, 0], [3.8, 3.8, 0], [3.8, 3.8, 3.8]])
    m = t * [1, 1, -1]
    assert f"{protein.kabsch_rmsd(m, t):.2f}" == "2.06" and protein.kabsch_rmsd(m, t, True) < 1e-9
    assert protein.lddt(m, t).mean() == 1.0
    assert 9 / 12 == 0.75 and f"{5 / 6:.2f}" == "0.83"
    mi = np.array([[0, 0.3, 0.2], [0.3, 0, 0.1], [0.2, 0.1, 0]])
    a = protein.apc(mi)
    assert np.allclose([a[0, 1], a[0, 2], a[1, 2]], [0.05, 0.0125, -0.05])
    apc = math.log10(300) + (0.5 - 0.44) / (0.85 - 0.44) * (3 - math.log10(300))
    model = 2 + (0.5 - 0.30) / (0.52 - 0.30) * math.log10(3)
    assert f"{apc:.3f}" == "2.554" and round(10 ** apc, -1) == 360
    assert f"{model:.3f}" == "2.434" and round(10 ** model, -1) == 270
    assert "about 360 sequences" in SOL and "about 270 sequences" in SOL


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
