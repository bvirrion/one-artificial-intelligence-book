"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def receptive_field(layers):
    r, j = 1, 1
    for kind in layers:
        r, j = (r + 2 * j, j) if kind == "conv" else (r + j, 2 * j)
    return r


def test_arithmetic():
    assert [(28 // p) ** 2 for p in (2, 4, 7)] == [196, 49, 16]
    assert [((28 // p) ** 2) ** 2 for p in (2, 4, 7)] == [38416, 2401, 256]
    assert (64 // 2) ** 2 == 1024 and 1024 ** 2 == 1048576
    path = ["conv", "conv", "pool", "conv", "conv", "pool", "conv", "conv"]
    assert receptive_field(path[:2]) == 5 and receptive_field(path[:3]) == 6
    assert receptive_field(path[:5]) == 14 and receptive_field(path) == 32
    assert round(0.0842 / 0.0232, 1) == 3.6 and round(1 - 0.67, 2) == 0.33
    assert round(340804 / 332944 - 1, 3) == 0.024 and round(11.21 / 0.67) == 17
    assert round(11.21 / 2.13, 1) == 5.3
    assert [round(b - a, 3) for a, b in ((0.3548, 0.4051), (0.2076, 0.5228), (0.3454, 0.6293))] \
        == [0.050, 0.315, 0.284]
    assert 784 ** 2 == 614656 and 196 ** 2 == 38416 and 49 ** 2 == 2401


@pytest.mark.reference
def test_skip_detail():
    text = run("skip_detail.py")
    for line in ("tiny-skips       90        0.1698        0.1825",
                 "tiny-no-skips    50        0.0533        0.1821",
                 "tiny-skips       10        0.0021        0.0232",
                 "tiny-no-skips    10        0.0020        0.0842"):
        assert line in text


@pytest.mark.reference
def test_zero_identity():
    text = run("zero_identity.py")
    assert "ada_zero=True : relative change per block 0.000 0.000 0.000 0.000; output size 0.000" \
        in text
    assert "ada_zero=False: relative change per block 0.393 0.377 0.410 0.408" in text


@pytest.mark.reference
def test_patch_params():
    text = run("patch_params.py")
    for line in ("196 tokens, 340,804 parameters (580 in and out, 12,544 position), 11.21 GFLOP",
                 "49 tokens, 332,944 parameters (2,128 in and out, 3,136 position), 2.13 GFLOP",
                 "16 tokens, 335,089 parameters (6,385 in and out, 1,024 position), 0.67 GFLOP"):
        assert line in text


@pytest.mark.reference
def test_shuffle_tokens():
    text = run("shuffle_tokens.py")
    assert "in place        0.3548     0.2076     0.3454" in text
    assert "shuffled        0.4051     0.5228     0.6293" in text
