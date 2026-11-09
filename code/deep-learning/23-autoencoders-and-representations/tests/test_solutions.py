"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "23-autoencoders-and-representations"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)

# The table of exercises/floor.py, as the problem prints it: k -> (sigma_k^2 per pixel, floor, share removed)
TABLE = {1: (0.025284, 0.06184, 0.290), 2: (0.015497, 0.04634, 0.468), 4: (0.004335, 0.03677, 0.578),
         8: (0.001678, 0.02679, 0.693), 16: (0.000520, 0.02049, 0.765), 32: (0.000229, 0.01517, 0.826),
         64: (0.000102, 0.01034, 0.881), 128: (0.000042, 0.00624, 0.928), 256: (0.000016, 0.00290, 0.967)}
AE = {2: 0.0319, 4: 0.0227, 8: 0.0182, 16: 0.0165, 32: 0.0162, 64: 0.0160, 128: 0.0155}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_count():
    text = run("count.py")
    assert "weights and biases per layer: [200960, 8224, 8448, 201488] sum 419120" in text
    assert "encoder 209184, decoder 209936" in text and "ratio of numbers 24.5, ratio of bytes 6.12" in text
    assert "419\\,120" in SOL and "209\\,184" in SOL and "209\\,936" in SOL and "a ratio of 6.12" in SOL


def test_problem_table_is_consistent_and_printed():
    for k, (_, floor, share) in TABLE.items():
        assert round(1 - floor / 0.08712, 3) == pytest.approx(share, abs=0.0015)
        assert f"{k} & " in TEX
    for k in (2, 4, 8, 16, 32, 64, 128):
        assert f"{AE[k]}" in TEX


def test_problem_part_ii():
    assert round(100 * (1 - TABLE[32][2]), 1) == 17.4 and "$1 - 0.826 = 17.4\\,\\%$" in SOL
    assert round(TABLE[2][0] / TABLE[32][0]) == 68 and "about 68 times more" in SOL
    shares = {k: round(100 * (AE[k] - TABLE[k][1]) / TABLE[k][1], 1) for k in (2, 8, 16, 32)}
    assert shares == {2: -31.2, 8: -32.1, 16: -19.5, 32: 6.8}
    for text in ("31.2\\,\\% below", "32.1\\,\\% below", "19.5\\,\\% below", "6.8\\,\\% above"):
        assert text in SOL

    def matching(error, lo, hi):
        t = (TABLE[lo][1] - error) / (TABLE[lo][1] - TABLE[hi][1])
        return t, 2 ** (math.log2(lo) + t)

    t2, k2 = matching(AE[2], 4, 8)
    t8, k8 = matching(AE[8], 16, 32)
    assert (round(t2, 3), round(k2, 1), round(t8, 3), round(k8, 1)) == (0.488, 5.6, 0.430, 21.6)
    assert round(k2 / 2, 1) == 2.8 and round(k8 / 8, 1) == 2.7
    assert "$k = 5.6$" in SOL and "$k = 21.6$" in SOL and "about 2.7 to 2.8 linear ones" in SOL


def test_problem_parts_iii_and_iv():
    assert round(0.02113 - 0.01517, 5) == 0.00596 and round(100 * 0.00596 / 0.01517, 1) == 39.3
    assert round(0.01543 - 0.01517, 5) == 0.00026 and round(100 * 0.00026 / 0.01517, 1) == 1.7
    assert round(TABLE[1][0] / TABLE[32][0]) == 110 and "$0.025284/0.000229 = 110$" in SOL
    assert round(0.0319 - 0.04634, 4) == -0.0144 and round(0.0162 - 0.01517, 4) == 0.0010
    pixel = 0.012 * 0.353**2
    assert round(pixel, 4) == 0.0015 and round(0.01517 / pixel) == 10 and round(0.0064 / pixel) == 4
    assert "$0.012 \\times 0.353^2 = 0.0015$" in SOL


def test_exercise_3_arithmetic():
    assert round(0.5 * 0.809**2, 3) == 0.327 and round(0.327 / 0.4385, 2) == 0.75
    assert round((2.022 - 1) ** 2, 2) == 1.04 and round(0.3562 + 0.0823, 4) == 0.4385


@pytest.mark.reference
def test_exercise_2_floor():
    text = run("floor.py")
    assert "total: 0.08712 per pixel" in text
    for k, (energy, floor, share) in TABLE.items():
        assert f" {k:3d}   {energy:19.6f}   {floor:19.5f}   {share:23.3f}" in text


@pytest.mark.reference
def test_exercise_3_clip():
    text = run("clip.py")
    assert "pixels at exactly 0 before scaling: 0.500; they become -0.809" in text
    assert "below 0: share 0.603, contribution 0.3562" in text and "above 1: share 0.251, contribution 0.0823" in text
    assert "floor: 0.4385; largest value 2.022" in text


@pytest.mark.reference
def test_exercise_4_longer():
    text = run("longer.py")
    errors = {(256, 5): 0.0155, (256, 20): 0.0094, (1024, 5): 0.0113, (1024, 20): 0.0064}
    for (width, epochs), error in errors.items():
        assert f"width {width:4d}, {epochs:2d} epochs: train" in text and f"test {error:.4f}" in text
    assert (round(100 * (1 - 0.0094 / 0.0155)), round(100 * (1 - 0.0064 / 0.0113))) == (39, 43)
    assert (round(100 * (1 - 0.0113 / 0.0155)), round(100 * (1 - 0.0064 / 0.0094))) == (27, 32)
    assert "0.0064 after 20, PCA's error exactly" in SOL


@pytest.mark.reference
def test_exercise_5_wide_relu():
    text = run("wide_relu.py")
    assert "test 0.00727, noise 0.10356" in text
    assert "code units active per image: 723 of 1024; never active on the test set: 144" in text
    assert "probe on the trained code: with 100 labels 0.714, with 1000 0.800" in text
    assert "probe on the untrained code: with 100 labels 0.698, with 1000 0.799" in text
    assert round(71.4 - 69.8, 1) == 1.6 and "training adds 1.6 points" in SOL


@pytest.mark.reference
def test_exercise_6_mask_rate():
    text = run("mask_rate.py")
    for p, masked, clean, score in ((25, "0.0180", "0.0254", "0.783"), (50, "0.0200", "0.0575", "0.784"),
                                    (75, "0.0242", "0.1115", "0.786")):
        assert f"masking {p}%: error on masked test images {masked}, on clean ones {clean}, probe {score}" in text
    assert "0.0180, 0.0200 and 0.0242" in SOL and "0.0254, 0.0575 and 0.1115" in SOL


@pytest.mark.reference
def test_exercise_7_interpolate():
    text = run("interpolate.py")
    for t, decoded, blend in ((0.0, "0.0091", "0.0046"), (0.5, "0.0107", "0.0161"), (1.0, "0.0079", "0.0111")):
        line = next(row for row in text.splitlines() if row.startswith(f"{t:5.2f}"))
        assert line.split()[1:] == [decoded, blend]
    assert "0.0107 from the nearest training image and the pixel blend 0.0161" in SOL


@pytest.mark.reference
def test_exercise_8_worth():
    text = run("worth.py")
    rows = {(int(w), int(e)): (float(err), float(p)) for w, e, err, p in
            (line.split() for line in text.splitlines()[1:])}
    assert rows[(1024, 20)] == (0.0087, 0.785) and rows[(256, 20)] == (0.0107, 0.778)
    assert rows[(1024, 5)] == (0.0117, 0.785) and rows[(256, 5)] == (0.0162, 0.780) and rows[(64, 1)] == (0.0392, 0.744)
    by_error = sorted(rows, key=lambda r: rows[r][0])
    assert by_error[0] == (1024, 20) and by_error[1] == (256, 20) and by_error[-1] == (64, 1)
    assert max(rows.values(), key=lambda v: v[1])[1] == 0.785 and min(v[1] for v in rows.values()) == 0.744
    assert round(1 - 0.0087 / 0.0117, 2) == 0.26 and round(0.0162 / 0.0107 - 1, 2) == 0.51
