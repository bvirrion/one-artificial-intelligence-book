"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "24-contrastive-learning"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_count():
    text = run("count.py")
    assert "encoder [448, 4640, 18496, 73856] 97440" in text and "head [16512, 8256] 24768" in text
    assert round(100 * 73_856 / 97_440, 1) == 75.8 and "$73\\,856 / 97\\,440 = 75.8\\,\\%$" in SOL
    assert "24\\,768" in SOL and "97\\,440" in SOL


def test_exercise_2_floor():
    text = run("floor.py")
    for t, floor in (("0.05", "0.0000"), ("0.2", "0.9728"), ("1.0", "4.5402"), ("5.0", "5.3406")):
        assert f"{t:>11}   {floor:>17}" in text
    assert "0.0000 at $\\tau = 0.05$, 0.9728 at 0.2, 4.5402 at 1 and 5.3406 at 5" in SOL
    assert round(math.log(255) - 4.5402, 3) == 1.001 and round(math.log(255) - 5.3406, 3) == 0.201
    assert "1.001 and 0.201 nats" in SOL


def test_exercise_3_blank():
    text = run("blank.py")
    assert "recolour  views with under a tenth of their image's spread: 5.19%, of which grey 99.6%" in text
    assert "augment   views with under a tenth of their image's spread: 5.31%" in text
    assert "images whose grey version has under a tenth of their spread: 16.31%" in text
    assert "5.19\\,\\% of views" in SOL and "99.6\\,\\%" in SOL and "$0.2 \\times 16.31 = 3.26\\,\\%$" in SOL


@pytest.mark.reference
def test_exercise_4_leak():
    text = run("leak.py")
    assert "pixels       fitted on train 0.268   fitted on the test set itself 1.000" in text
    assert "untrained    fitted on train 0.458   fitted on the test set itself 0.637" in text
    assert "contrastive  fitted on train 0.838   fitted on the test set itself 0.863" in text
    assert "100.0, 63.7 and 86.3\\,\\%: gains of 73.2, 17.9 and 2.5 points" in SOL


@pytest.mark.reference
def test_exercise_5_batch():
    text = run("batch.py")
    for row in ("   32    4000        4.143              1.681            2.462   0.809",
                "  128    1000        5.541              3.150            2.391   0.838",
                "  512     250        6.930              5.449            1.482   0.651"):
        assert row in text
    assert "The ceiling rises from 4.143 to 5.541 and 6.930 nats" in SOL
    assert "2.462, 2.391 and 1.482 nats. The probes read 80.9, 83.8 and 65.1\\,\\%" in SOL
    assert 32 * 4_000 == 128 * 1_000 == 512 * 250 == 128_000 and "128\\,000 images" in TEX


@pytest.mark.reference
def test_exercise_6_alignment_and_uniformity():
    text = run("align_uniform.py")
    assert "untrained            0.000       -0.001" in text
    assert "contrastive          0.382       -2.942" in text
    assert "collapsed            0.000        0.000" in text
    assert "$-0.001$, $-2.942$ and $0.000$" in SOL


@pytest.mark.reference
def test_exercise_7_labels():
    text = run("labels.py")
    for row in ("   100   0.179   0.273   0.747   0.905", "   300   0.259   0.350   0.820   0.940",
                "  1000   0.268   0.458   0.838   0.966"):
        assert row in text
    assert "1\\,000 & 0.268 & 0.458 & 0.838 & 0.966" in SOL
    assert round(83.8 - 74.7, 1) == 9.1 and round(96.6 - 90.5, 1) == 6.1


@pytest.mark.reference
def test_exercise_8_hardness():
    text = run("hardness.py")
    for t, share, own in (("0.05", "0.550", "0.151"), ("0.2", "0.327", "0.069"), ("1.0", "0.020", "0.004"),
                          ("5.0", "0.020", "0.004")):
        assert f"{t:>11}   {share:>40}   {own:>17}" in text
    assert round(5 / 254, 3) == 0.020
    assert "55.0\\,\\% of the strangers' weight at $\\tau = 0.05$, 32.7\\,\\% at 0.2" in SOL


def test_problem_ceiling_table():
    text = run("ceiling.py")
    assert "mutual information 9.312 nats" in text
    for k, est, gap, other in ((16, "2.763", "0.009", "2.762"), (64, "4.129", "0.030", "4.117"),
                               (256, "5.453", "0.092", "5.436"), (512, "6.082", "0.156", "6.054"),
                               (1024, "6.685", "0.247", "6.641"), (4096, "7.673", "0.645", "7.579")):
        assert f"{k:5d}  {math.log(k):6.3f}  {est:>9}  {gap:>16}  {other:>26}" in text
        assert f"{k} & {math.log(k):.3f} & {est} & {gap} & {other}" in TEX
    assert "K for ln K to reach the mutual information: 11,066" in text and "11\\,066" in SOL
    assert round(-4 * math.log(1 - 0.95**2), 3) == 9.312
    assert round(9.312 - 2.763, 3) == 6.549 and round(9.312 - 7.673, 3) == 1.639


def test_problem_part_iv():
    text = run("ceiling.py", "1")
    assert "mutual information 1.164 nats" in text
    assert "K = 16, 1,000 batches: mean 1.038, largest 1.650, above the information 29.1%" in text
    for k, est in ((16, "1.031"), (32, "1.080"), (64, "1.118"), (128, "1.120"), (256, "1.157"),
                   (512, "1.166"), (1024, "1.144"), (2048, "1.163"), (4096, "1.165")):
        assert f"{k:5d}  {math.log(k):6.3f}  {est:>9}" in text
    assert "1.031 at $K = 16$, 1.080 at 32 and 1.118 at 64" in SOL
    assert round(1.650 - 1.038, 2) == 0.61 and math.log(4) > 1.164 > math.log(3)


def test_problem_parts_i_and_iii():
    assert round(math.log(1023), 3) == 6.930 and round(math.log(63), 3) == 4.143
    assert round(math.log(255) - 3.150, 3) == 2.391 and round(math.log(255) - 1.362, 3) == 4.179
    assert round(4.179 - 2.391, 3) == 1.788
    assert round(math.log(65_536), 3) == 11.090 and math.ceil((65_536 + 1) / 2) == 32_769
    assert round(math.log(2047), 2) == 7.62
    assert round(1 / (2 * (1 - 0.95**2)), 1) == 5.1
