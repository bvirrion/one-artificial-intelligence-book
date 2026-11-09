"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "25-non-contrastive-and-masked-learning"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_and_problem_5_directions():
    text = run("directions_spread.py")
    for k, axis, rotated in ((1, "0.0156", "0.1035"), (2, "0.0221", "0.1128"), (4, "0.0313", "0.1185"),
                             (16, "0.0625", "0.1239"), (64, "0.1250", "0.1250")):
        assert f"{k:2d}   {axis}   {k ** 0.5 / 64:.4f}      {rotated}" in text
    assert "0.0156, 0.0221, 0.0313, 0.0625 and 0.1250 against 0.0156, 0.0221, 0.0312, 0.0625 and 0.1250" in SOL
    assert "0.1035, 0.1128 and 0.1185 for $k = 1$, 2 and 4" in SOL
    assert round(math.sqrt(2 / (math.pi * 64)), 4) == 0.0997 and "$\\sqrt{2/(\\pi d)} = 0.0997$" in SOL
    assert "isotropic cloud of 500 rows: spread 0.1249, 63 of 64 directions for 99% of the variance" in text
    assert "An isotropic cloud of 500 rows needs 63 of 64" in SOL


def test_exercise_2_ages():
    ages = [round(t / (1 - t)) for t in (0.9, 0.99, 0.999)]
    lives = [round(math.log(2) / math.log(1 / t), 1) for t in (0.9, 0.99, 0.999)]
    assert ages == [9, 99, 999] and lives == [6.6, 69.0, 692.8]
    assert "9, 99 and 999 steps" in SOL and "6.6, 69.0 and 692.8 steps" in SOL
    assert round(0.999 ** 1000, 3) == 0.368 and "$0.999^{1000} = 0.368$" in SOL


def test_exercise_3_half_gradient():
    text = run("half_gradient.py")
    assert "largest |held - free / 2|: 1.2e-10" in text and "length ratio held / free:  0.5000" in text
    assert "$1.2 \\times 10^{-10}$ after halving, and a length ratio of 0.5000" in SOL


@pytest.mark.reference
def test_exercise_4_vicreg_paper():
    text = run("vicreg_paper.py")
    assert "invariance summed over the 64 dimensions: loss 24.750, probe 0.261" in text
    assert round(25 * (1 - math.sqrt(1e-4)), 3) == 24.750 and "$25 \\times 0.99$" in SOL
    assert "The probe reads 26.1\\,\\%, against 86.3\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_5_fast_predictor():
    text = run("fast_predictor.py")
    assert "tau 0, predictor learning rate x 1: spread 0.0950, probe 0.642" in text
    assert "tau 0, predictor learning rate x10: spread 0.1016, probe 0.768" in text
    assert round(76.8 - 64.2, 1) == 12.6 and "76.8\\,\\%, 12.6 points more, with a detector of 0.1016" in SOL


@pytest.mark.reference
def test_exercise_6_standardised_targets():
    text = run("mae_normalised.py")
    assert "standardised patches as targets: loss 0.6385, probe 0.336" in text
    assert round(47 / 48, 3) == 0.979 and round(100 * (1 - 0.6385 / (47 / 48))) == 35
    assert "ends at 0.6385, 35\\,\\% below the flat guess, and the probe rises from 27.8 to 33.6\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_7_vicreg_terms():
    text = run("vicreg_terms.py")
    assert "no variance term     0.0004   0.245                         19       10" in text
    assert "no covariance term   0.0736   0.359                          3        7" in text
    assert "no variance term & 0.0004 & 0.245 & 19 & 10" in SOL
    assert "no covariance term & 0.0736 & 0.359 & 3 & 7" in SOL


@pytest.mark.reference
def test_exercise_8_frozen_predictor():
    text = run("frozen_predictor.py")
    assert "predictor frozen: loss -0.273, spread 0.0840, probe 0.276" in text
    assert "The loss stays at $-0.273$" in SOL and "a healthy 0.0840, and the probe ends at 27.6\\,\\%" in SOL


@pytest.mark.reference
def test_problem_detector_table_and_details():
    text = run("detector.py")
    for line in text.splitlines()[2:13]:
        name, *cells = line.split("  ")
        cells = [c.strip() for c in cells if c.strip()]
        if name.startswith("BYOL, tau 0.0"):
            continue
        label = (name.strip().replace("tau 1.0", "$\\tau = 1$").replace("tau 0.999", "$\\tau = 0.999$")
                 .replace("tau 0.99", "$\\tau = 0.99$").replace("tau 0.9", "$\\tau = 0.9$")
                 .replace("2,000", "2\\,000").replace("BN output", "BN on output"))
        row = " & ".join([label, *[c.replace("-", "--") if c == "-" else c for c in cells]])
        assert row in TEX, row
    assert "alarms at steps [780, 830, 840, 850," in text and "BYOL, tau 0.999: alarms at steps [130]" in text
    assert "loss first below -0.99 after 718 steps" in text and "first went below $-0.99$ after 718 steps" in SOL
    assert "SimSiam: loss over the 25 steps before steps 100, 200, 500, 1000: -0.710, -0.773, -0.851, -0.930" in text
    assert "no stop-gradient: loss over the 25 steps before steps 100, 200, 500, 1000: -0.998," in text
    assert "no stop, BN output: loss over the 25 steps before steps 100, 200, 500, 1000: -0.914, -0.963," in text
    assert "it is $-0.914$, against $-0.710$" in SOL and "$-0.963$ at step 200" in SOL
    assert "|beta| 3.22, |gamma| 4.03 (at the start 0 and 8)" in text
    assert "78.6% within cosine 0.999 of their mean direction; distance from the mean: median 4.5, largest 118.5" in text
    assert "78.6\\,\\% of them" in SOL and "median distance of 4.5" in SOL and "at 118.5" in SOL


def test_problem_derived_numbers():
    assert round(0.1 * math.sqrt(1 - 1 / 64) / 8, 4) == 0.0124
    assert round(math.sqrt(500 / 499), 4) == 1.0010
    assert round(math.sqrt(0.001 / 64), 4) == 0.0040
    assert round(0.5 / 8, 4) == 0.0625 and round(0.16 / 8, 2) == 0.02
    assert round(3 / 191, 3) == 0.016 and "$3/191 = 1.6\\,\\%$" in SOL
    assert round(100 * 50 / 768, 1) == 6.5 and "about 6.5\\,\\% more compute" in SOL
    assert 500 * 64 ** 2 == 2_048_000
    assert round(9 / math.sqrt(12), 2) == 2.60 and round(81 / 12, 2) == 6.75
    assert round(49.1 - 45.8, 1) == 3.3
