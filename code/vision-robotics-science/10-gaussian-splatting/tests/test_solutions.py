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
    ("ellipse_hand.py", ("Sigma' = diag(3.2400, 0.8100) px^2; half-axes at 3 sigma 5.40 and 2.70 px", "code: [[3.24, 0.0], [0.0, 0.81]]")),
    ("four_splats.py", ("front to back: weights [0.5, 0.15, 0.28, 0.014], background 0.0560, colour [0.514, 0.164, 0.294]",
                        "reversed: weights [0.2, 0.64, 0.048, 0.056], background 0.0560, colour [0.256, 0.248, 0.84]")),
    ("splat_memory.py", ("ours: 14 numbers, 56 bytes; 3 million splats: 168 MB",
                         "spherical harmonics of degree 3: 59 numbers, 236 bytes; 3 million splats: 708 MB", "chapter 9: 253 kB")),
    ("popping.py", ("3.90 m: order wrong in 13 of 32 columns, by 0.42", "3.99 m: order wrong in 16 of 32 columns, by 0.42",
                    "4.01 m: order wrong in 16 of 32 columns, by 0.42", "4.20 m: order wrong in 11 of 32 columns, by 0.42",
                    "the true image changes in 0 columns; the sorted one in 32, by 0.42")),
]

SLOW = [
    ("grad_threshold.py", ("start: percentiles 50/90/99 2.8e-05 4.5e-05 6.4e-05; above 3e-5: 226, above 2e-4: 0",
                           "after 3,000 steps: percentiles 50/90/99 1.5e-05 3.4e-05 4.9e-05; above 3e-5: 76, above 2e-4: 0")),
    ("opacities.py", ("fitted: 0 below 0.005 81 below 0.05 173 below 0.2 of 971",
                      "reset, then 300 steps: 17 below 0.005 39 below 0.05 332 below 0.2 of 971")),
    ("needle_penalty.py", ("no penalty: held-out on the ring 25.5 dB, from above 21.4 dB; axis ratio median 9.8, above 10: 48%",
                           "penalty 0.001: held-out on the ring 25.5 dB, from above 21.3 dB; axis ratio median 9.2, above 10: 6%",
                           "penalty 0.01: held-out on the ring 25.5 dB, from above 21.4 dB; axis ratio median 8.9, above 10: 0%")),
    ("views_above.py", ("20 ring views: held-out on the ring 25.5 dB, from above 21.4 dB; axis ratio median 9.8, above 10: 48%",
                        "20 ring views + 5 from above: held-out on the ring 25.6 dB, from above 24.4 dB; axis ratio median 8.9, above 10: 43%")),
    ("weekend.py", ("Part I by hand: variances 3.2643 and 3.2400 px^2", "Part I code: [[3.2643, 0.0], [0.0, 3.24]]",
                    "weights [0.6, 0.24, 0.096, 0.0384], background 0.0256; transmittance below 1e-4 after 11 splats",
                    "ours 56 bytes per splat; a million splats 56 MB", "degree-3 harmonics 236 bytes per splat; a million splats 236 MB",
                    "added per event [41, 74, 87, 44, 46, 26, 26, 28, 29, 24, 18, 15, 18]",
                    "held-out every 250 steps [23.0, 22.5, 24.6, 24.6, 25.3, 25.5, 25.8, 25.8, 26.0, 25.8, 25.9, 25.9]",
                    "NeRF, L = 6: held-out 24.9 dB, 63236 numbers = 253 kB, 3007488 multiply-adds per pixel",
                    "500 splats: held-out 25.5 dB, 7000 numbers = 28 kB, 3000 multiply-adds per pixel")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers_with_fitted_splats(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("$36 \\times 0.2 / 4 = 1.8$ and $36 \\times 0.1 / 4 = 0.9$", "$\\Sigma' = \\operatorname{diag}(3.24, 0.81)$",
                 "5.40 and 2.70 pixels", "transmittances are 1, 0.5, 0.35 and 0.07", "(0.514, 0.164, 0.294)",
                 "weights 0.2, 0.64, 0.048 and 0.056, colour (0.256, 0.248, 0.84)", "0.0560", "56 bytes; 3 million splats take 168\\,MB",
                 "59 numbers, 236 bytes, and 708\\,MB", "253\\,kB", "13 of 32 with the blue centre at 3.90\\,m, 16 at 3.99 and 4.01, 11 at 4.20",
                 "in all 32 columns at once, by 0.42", "$2.8 \\times 10^{-5}$, $4.5 \\times 10^{-5}$ and $6.4 \\times 10^{-5}$",
                 "226 of the 500 splats", "$1.5 \\times 10^{-5}$, $3.4 \\times 10^{-5}$ and $4.9 \\times 10^{-5}$; 76 pass",
                 "none is below 0.005, 81 are below 0.05 and 173 below 0.2", "17 are below 0.005, 39 below 0.05 and 332 below 0.2",
                 "25.5\\,dB on the ring and 21.4\\,dB from above, axis-ratio median 9.8 and 48\\,\\%",
                 "25.5 and 21.3\\,dB, median 9.2, 6\\,\\% above 10", "25.5 and 21.4\\,dB, median 8.9, none above 10",
                 "25.6 and 24.4\\,dB, 43\\,\\%", "win back 3.0\\,dB", "3.2643 and 3.2400 square pixels", "0.6, 0.24, 0.096 and 0.0384",
                 "$0.4^4 = 0.0256$", "from $n = 11$", "41, 74, 87, 44, 46, 26, 26, 28, 29, 24, 18, 15 and 18",
                 "25.3\\,dB at step 1\\,250, 25.8 at step 1\\,750 and 25.9 at step 3\\,000", "with 818 splats",
                 "24.9\\,dB held-out, 63\\,236 numbers or 253\\,kB, 3\\,007\\,488 multiply-adds per pixel",
                 "25.5\\,dB, 7\\,000 numbers or 28\\,kB", "62\\,656 weight products"):
        assert text in SOL, text


def test_hand_numbers():
    assert round((0.2 * 0.5) ** 2 + (0.01 * 0.75 ** 0.5) ** 2, 6) == 0.010075 and round(0.010075 * 324, 4) == 3.2643
    assert 3007488 // 48 == 62656 and round((976 - 818) / 976, 2) == 0.16 and round(24.4 - 21.4, 1) == 3.0
    assert round(0.4 ** 10, 6) > 1e-4 > 0.4 ** 11
