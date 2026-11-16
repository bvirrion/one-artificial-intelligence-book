"""The numbers the solutions quote, recomputed by their scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, *script.split()], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())




FAST = [
    ("linear_maps.py", ("gradient: [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0], [2.0, 0.0, 1.0]]",
                        "gradient x input: [[0.5, -1.0, 0.0], [0.0, 0.6, -0.8], [0.0, 0.0, 0.4]]",
                        "score -0.30; sum of integrated gradients -0.30")),
    ("saturation.py", ("gradient at x [0.0, 0.0]", "4 steps: integrated gradients [0.4, 0.4]",
                       "20 steps: integrated gradients [0.48, 0.48]", "100 steps: integrated gradients [0.496, 0.496]")),
]
# Each loads Fashion-MNIST and a cached model, or trains one: 10 s to 2 min.
SLOW = [
    ("independent.py", ("gradient: 0.516 0.158 0.133", "SmoothGrad: 0.751 0.177 0.136", "grad x input: 0.917 0.881 0.880",
                        "integrated: 0.937 0.880 0.879", "Grad-CAM: 0.805 (58 empty) 0.011 (68 empty) -0.152 (43 empty)",
                        "occlusion: 0.947 0.752 0.726")),
    ("occlusion_fill.py", ("black: share on the background 0.135", "grey: share on the background 0.693; rank correlation with black -0.345",
                           "mean 0.287: share on the background 0.570; rank correlation with black 0.018")),
    ("deletion_object.py", ("random: probability after deleting 5, 10, 20 %: 0.840 0.806 0.727",
                            "random, object only: probability after deleting 5, 10, 20 %: 0.819 0.713 0.455",
                            "gradient: probability after deleting 5, 10, 20 %: 0.806 0.743 0.627")),
    ("cam_layer.py", ("28 x 28 layer: 100 of 100 maps not empty; share on the mark 0.001",
                      "14 x 14 layer: 0 of 100 maps not empty; share on the mark none")),
    ("weekend.py", ("gradient [2.0, -1.0, 0.5], gradient x input [2.0, -0.5, 0.0], S(x) - S(0) = 1.5",
                    "test accuracy, no watermark anywhere: 0.856", "trained: largest error 3.99%",
                    "fully re-initialised: largest error 19.18%", "gradient: 1.000 0.215 0.126 0.072",
                    "SmoothGrad: 1.000 0.253 0.178 0.125", "integrated: 1.000 0.581 0.533 0.505",
                    "Grad-CAM: 1.000 0.503 0.251 0.340 (3 empty)", "discs, no watermark: called a disc 0.449",
                    "discs, watermarked: called a disc 1.000", "others, watermarked: called a disc 0.868",
                    "gradient: share of the map on the watermark 0.110", "SmoothGrad: share of the map on the watermark 0.142",
                    "integrated: share of the map on the watermark 0.359", "Grad-CAM: share of the map on the watermark 0.000")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_slow_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("$S(x) = -0.30$", "0.4, 0.48 and 0.496", "0.516, 0.158, 0.133", "0.751, 0.177, 0.136", "0.917, 0.881, 0.880",
                 "0.937, 0.880, 0.879", "0.947, 0.752, 0.726", "0.805 (58 maps empty), 0.011 (68 empty), $-0.152$ (43 empty)",
                 "0.135 with black, 0.693 with mid-grey, 0.570 with the mean test pixel (0.287)", "$-0.345$ and 0.018",
                 "random order 0.840, 0.806, 0.727", "0.819, 0.713, 0.455", "the gradient map 0.806, 0.743, 0.627",
                 "puts 0.001 of itself", "reaches 0.856", "3.99\\,\\%", "19.18\\,\\%", "gradient 0.215, 0.126, 0.072",
                 "SmoothGrad 0.253, 0.178, 0.125", "integrated gradients 0.581, 0.533, 0.505", "Grad-CAM 0.503, 0.251, 0.340",
                 "0.449 of the time, with it 1.000", "0.868 of the time", "gradient 0.110, SmoothGrad 0.142, integrated gradients 0.359, Grad-CAM 0.000"):
        assert text in SOL, text


def test_hand_numbers():
    from scipy import stats
    a, b = [0.9, -0.1, 0.4, 0.0], [-0.8, 0.2, 0.5, 0.1]
    assert round(stats.spearmanr(a, b)[0], 3) == -0.4
    assert stats.spearmanr([abs(v) for v in a], [abs(v) for v in b])[0] == 1.0
    assert 0.8 * 0.625 == 0.5 and round(1 - 6 * 14 / 60, 1) == -0.4
    assert [round(0.5 - v, 3) for v in (0.4, 0.48, 0.496)] == [0.1, 0.02, 0.004]
    assert round(2 / 256, 3) == 0.008 and round(2 / 784, 3) == 0.003
