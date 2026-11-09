"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/21-from-small-to-large.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    saved = {d: 528 * d for d in (32, 64, 96, 128)}
    assert saved[32] == 16_896 and saved[64] == 33_792 and saved[96] == 50_688 and saved[128] == 67_584
    assert round(100 * 16_896 / 48_480, 1) == 34.9 and round(100 * 33_792 / 171_264, 1) == 19.7
    assert round(100 * 50_688 / 442_080, 1) == 11.5 and round(100 * 67_584 / 934_656, 1) == 7.2
    assert round(math.log(1.56e-2 / 5.89e-3) / math.log(3), 2) == 0.89
    assert round(math.log(1.56e-2 / 7.66e-3) / math.log(2), 2) == 1.03
    assert round(math.log(7.66e-3 / 5.89e-3) / math.log(1.5), 2) == 0.65
    assert round(8e-3 / 1.56e-2, 2) == 0.51 and round(8e-3 / 7.66e-3, 2) == 1.04 and round(5.333e-3 / 5.89e-3, 2) == 0.91
    assert round((0.0121 / 0.0025) ** 2, 1) == 23.4 and round((0.0121 / 0.001) ** 2, 1) == 146.4
    assert round(147 * 48.9 / 3600, 1) == 2.0
    assert round(100 / 1024 * 100, 1) == 9.8 and round(100 / 512 * 100, 1) == 19.5
    assert round((3.5957 + 3.6197) / 2, 4) == 3.6077 and round(3.6880 - 3.6077, 3) == 0.080
    effects = (0.0502, 0.3141, 0.0009)
    mean = sum(effects) / 3
    sd = math.sqrt(sum((e - mean) ** 2 for e in effects) / 2)
    assert round(mean, 2) == 0.12 and round(sd, 2) == 0.17
    assert round((0.2695 + 0.3159) / 2, 2) == 0.29 and round((0.0502 + 0.3141) / 2, 2) == 0.18
    assert round(0.0507 / 0.0158, 1) == 3.2
    two = 0.0121 / math.sqrt(2)
    assert round((0.0507 + 0.0326) / 2, 3) == 0.042 and round(0.0417 / two, 1) == 4.9
    assert round((0.0302 - 0.0040) / 2, 3) == 0.013 and round(0.0131 / two, 1) == 1.5
    for text in ("34.9\\,\\%", "$d^{-0.89}$", "0.51, 1.04 and 0.91", "147 seeds", "0.175"):
        assert text in SOL, text


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "peaks_fit.py": ("G1: d 32, best peak near 1.56e-02", "G3: d 64, best peak near 7.66e-03",
                         "G4: d 96, best peak near 5.89e-03"),
        "rank_null.py": ("P(rho >= 0.6) = 0.175", "P(rho >= 0.9) = 0.042"),
        "tie_seed3.py": ("seed 1: plain 3.0868, tied 3.1370, effect +0.0502",
                         "seed 2: plain 3.0947, tied 3.4088, effect +0.3141; tied training loss of the last tenth 3.4388",
                         "seed 3: plain 3.0898, tied 3.0908, effect +0.0009"),
        "ff_law.py": ("G1: 8,320 more parameters (+17%); the law: -0.0811; measured: +0.0585",
                      "G3: 66,048 more parameters (+39%); the law: -0.0377; measured: -0.0453",
                      "G4: 222,336 more parameters (+50%); the law: -0.0158; measured: -0.0507"),
        "g4_seed2.py": ("tied head        G4 seeds 1 and 2: -0.0302, +0.0040; mean -0.0131",
                        "feed-forward x8  G4 seeds 1 and 2: -0.0507, -0.0326; mean -0.0417"),
        "proxy.py": ("G1 for G4: rank correlation -0.42, signs agree 6 of 9; beyond two noises 4, of which 2",
                     "G3 for G4: rank correlation +0.75, signs agree 7 of 9; beyond two noises 6, of which 5",
                     "effects above 0.1: 3, with G4's sign 3", "effects above 0.05: 4, with G4's sign 3"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
