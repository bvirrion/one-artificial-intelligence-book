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
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("fog_hand.py", ("exact transmittance exp(-0.5 x 2.0) = 0.367879", "4 steps: product of (1 - alpha) = 0.367879",
                     "64 steps: product of (1 - alpha) = 0.367879",
                     "weights 0.3935 and 0.3834, background 0.2231 = exp(-1.5) = 0.2231")),
    ("psnr_hand.py", ("0.05 everywhere: 26.02 dB", "0.1 on one pixel in four: 26.02 dB", "20 dB: root-mean-square error 0.1000",
                      "30 dB: root-mean-square error 0.0316", "40 dB: root-mean-square error 0.0100")),
    ("encoding_hand.py", ("L = 2: shortest period 2.0000 m", "L = 6: shortest period 0.1250 m", "L = 10: shortest period 0.0078 m",
                          "one pixel at 4 m: 0.1111 m; at 2.5 m: 0.0694 m")),
    ("icdf_check.py", ("weight 0.6925, share of fine samples 0.6928", "weight 0.3073, share of fine samples 0.3071",
                       "bin 0 (1.00 to 1.41 m): weight 0.0000, share of fine samples 0.0000", "largest difference over the 16 bins 0.0002")),
    ("samples_n.py", ("16 samples, 0.4062 m apart: 105 pixels on a sphere; depth error median 0.1816 m, largest 1.1997 m",
                      "32 samples, 0.2031 m apart: 114 pixels on a sphere; depth error median 0.1164 m",
                      "64 samples, 0.1016 m apart: 114 pixels on a sphere; depth error median 0.0555 m",
                      "128 samples, 0.0508 m apart: 114 pixels on a sphere; depth error median 0.0323 m",
                      "256 samples, 0.0254 m apart: 114 pixels on a sphere; depth error median 0.0295 m")),
    ("weekend.py", ("transmittance 0.2231; 20 steps of 0.25 m: 0.2231", "step 0.2 m: worst relative error 0.4648",
                    "step 0.05 m: worst relative error 0.1001", "step 0.01 m: worst relative error 0.0196",
                    "sky of 0.9: 40.9 dB", "sigma 2 per m: rule 0.00500 m, measured 0.00505 m",
                    "sigma 10 per m: rule 0.00100 m, measured 0.00099 m", "sigma 40 per m: rule 0.00025 m, measured 0.00026 m",
                    "sigma 40, step 0.1354 m: sigma x step 5.4")),
]

SLOW = [
    ("geometry.py", ("L = 0: occupancy IoU 0.551; density outside the solids 41%",
                     "L = 2: occupancy IoU 0.763; density outside the solids 14%",
                     "L = 6: occupancy IoU 0.752; density outside the solids 14%",
                     "L = 10: occupancy IoU 0.741; density outside the solids 11%")),
    ("hier_render.py", ("trained stratified, rendered midpoint 48: 24.9 dB", "trained stratified, rendered midpoint 192: 25.1 dB",
                        "trained stratified, rendered hierarchical 48: 24.2 dB", "trained stratified, rendered hierarchical 96: 25.0 dB",
                        "trained hierarchical, rendered midpoint 48: 23.5 dB", "trained hierarchical, rendered midpoint 192: 24.4 dB",
                        "trained hierarchical, rendered hierarchical 48: 23.3 dB",
                        "trained hierarchical, rendered hierarchical 96: 24.3 dB",
                        "trained stratified, held-out every 500 steps: 16.6 18.0 20.0 21.9 23.4 23.9 24.3 24.9",
                        "trained hierarchical, held-out every 500 steps: 16.6 17.9 20.0 21.7 22.1 22.8 23.1 23.3")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers_with_trained_models(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("$e^{-0.5 \\times 2} = e^{-1} = 0.367879$", "0.367879 for 4, 8 and 64 steps", "$w_1 = 1 - e^{-0.5} = 0.3935$",
                 "$e^{-0.5}(1 - e^{-1}) = 0.3834$", "$1 - 0.3935 - 0.3834 = 0.2231 = e^{-1.5}$", "= 26.02$\\,dB",
                 "0.1000 for 20\\,dB, 0.0316 for 30 and 0.0100 for 40", "105 pixels see a sphere", "median depth error is 0.18\\,m",
                 "the largest 1.20\\,m", "0.116, 0.056, 0.032", "0.0295 at 256 samples, 0.0254\\,m apart",
                 "2.0\\,m for $L = 2$, 0.125\\,m for $L = 6$ and 0.0078\\,m for $L = 10$", "$4 / 36 = 0.111$\\,m at 4\\,m and 0.069\\,m",
                 "weight of 0.6925 and receives 0.6928", "bin 7 has 0.3073 and receives 0.3071", "is 0.0002",
                 "$L = 0$, 0.551 and 41\\,\\%; $L = 2$, 0.763 and 14\\,\\%; $L = 6$, 0.752 and 14\\,\\%; $L = 10$, 0.741 and 11\\,\\%",
                 "24.9\\,dB at 48 midpoints, 25.1 at 192, 24.2 at 24 + 24 hierarchical samples and 25.0 at 48 + 48",
                 "scores 23.5, 24.4, 23.3 and 24.3", "(21.7 against 21.9)", "23.3 against 24.9 at step 4\\,000",
                 "0.4648 with steps of 0.2\\,m, 0.1001 with 0.05\\,m and 0.0196 with 0.01\\,m", "= 40.9$\\,dB",
                 "0.00505\\,m for $\\sigma = 2$ (rule 0.00500)", "0.00099\\,m for $\\sigma = 10$ (rule 0.00100)",
                 "0.00026\\,m for $\\sigma = 40$ (rule 0.00025)", "0.1354\\,m apart, have $\\sigma\\delta = 5.4$"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(10 * __import__("math").log10(1 / 0.0025), 2) == 26.02
    assert round(4 / 36, 3) == 0.111 and round(4 / 36 * 2.5 / 4, 3) == 0.069
    assert round((0.7 * 0.3 / 1e5) ** 0.5, 4) == 0.0014
    assert round(1 / (14e-5), -3) == 7000
    assert round(0.1111 / 0.0078) == 14 and round(4 / 36 * 2, 2) == 0.22 and round(0.0694 * 2, 2) == 0.14
