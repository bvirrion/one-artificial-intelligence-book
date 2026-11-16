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
    ("fov.py", ("focal length 2000 pixels", "horizontal field of view 90.00", "vertical field of view 73.74",
                "f = 56 on 64 pixels: 59.49")),
    ("by_hand.py", ("K X = [69.6, 52.8, 2.0], pixel (34.8, 26.4)", "K X = [-58.4, -75.2, -2.0], pixel (29.2, 37.6)")),
    ("weak_perspective.py", ("1 m: near / far = 1.500; one scale is off by +25.0 % on the near face and -16.7 %",
                             "4 m: near / far = 1.125; one scale is off by +6.2 % on the near face and -5.6 %",
                             "20 m: near / far = 1.025; one scale is off by +1.3 % on the near face and -1.2 %",
                             "100 m: near / far = 1.005; one scale is off by +0.2 % on the near face and -0.2 %")),
    ("half_pixel.py", ("covers 156 pixels, centred at column 32.00, row 32.00",
                       "covers 149 pixels, centred at column 32.50, row 32.50")),
    ("dolly_limit.py", ("worst difference 0.004 pixels", "at d = 4.583 m", "d = 1000: wall 111.64 pixels, back face 27.99")),
    ("fold.py", ("at r = 1.0541, where r_d = 0.7027", "the image corner is at r = 0.8081 (inside", "r = 1.6162 (past",
                 "r_d = 0.60: Newton ends at r = 0.7052, which distorts to 0.6000",
                 "r_d = 0.70: Newton ends at r = 1.0000, which distorts to 0.7000",
                 "r_d = 0.71: Newton ends at r = 1.0648, which distorts to 0.7026")),
    ("weekend.py", ("10 m ahead: pixel (820.0, 490.0)", "20 m ahead: pixel (730.0, 425.0)", "40 m ahead: pixel (685.0, 392.5)",
                    "row 490 -> distance 10.00 m; row 370 -> 130.00 m", "pitch down: row 307.6",
                    "15 m: 1000 pixels", "a 25-pixel sign: 30.0 m",
                    "at 10 m: h = 75.00 pixels; one pixel less -> 10.14 m, one more -> 9.87 m; first order 0.13 m",
                    "at 30 m: h = 25.00 pixels; one pixel less -> 31.25 m, one more -> 28.85 m; first order 1.20 m",
                    "at 60 m: h = 12.50 pixels; one pixel less -> 65.22 m, one more -> 55.56 m; first order 4.80 m",
                    "times 0.80", "r = 0.1: r_d = 0.0999, moved 0.10 pixels; local scale 1 + 3 k1 r^2 = 0.9970",
                    "r = 0.3: r_d = 0.2973, moved 2.70", "r = 0.6: r_d = 0.5784, moved 21.60 pixels; local scale 1 + 3 k1 r^2 = 0.8920",
                    "Newton 1: r = 0.599909", "Newton 2: r = 0.600000",
                    "errors 0.500 0.583 0.447 0.721; root mean square 0.572", "row 426.3 instead of 425.0",
                    "7.0 % = 2.10 m")),
]
SLOW = [
    ("parallel_views.py", ("0.0 degrees: closed form fx 6775.05 fy 6855.35", "1.1 degrees: closed form fx 1962.24",
                           "5.7 degrees: closed form fx 540.37", "17.2 degrees: closed form fx 494.84",
                           "34.4 degrees: closed form fx 495.72")),
    ("calib_seeds.py", ("3 views: fx error, closed form: mean +3.33, sd 10.84; refined: mean +0.63, sd 7.80; reprojection error 0.404",
                        "8 views: fx error, closed form: mean +0.86, sd 2.94; refined: mean +0.26, sd 2.82; reprojection error 0.407",
                        "20 views: fx error, closed form: mean +0.52, sd 2.04; refined: mean +0.16, sd 1.77; reprojection error 0.410")),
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
    for text in ("-0.01935", "0.59991", "0.892", "6\\,775", "1\\,962", "mean $+3.33$ and standard deviation 10.84",
                 "$+0.63$ and 7.80", "0.404, 0.407 and 0.410", "1\\,739", "$(32.50, 32.50)$"):
        assert text in SOL, text


def test_hand_numbers_of_the_weekend_problem():
    g = 0.5784 * (1 - 0.1 * 0.5784**2) - 0.5784
    d = 1 - 0.3 * 0.5784**2
    assert round(g, 5) == -0.01935 and round(d, 5) == 0.89964 and round(0.5784 - g / d, 5) == 0.59991
    assert round(1 / 0.892, 2) == 1.12 and round(6 / 0.00345) == 1739
    assert round((0.25 + 0.34 + 0.20 + 0.52) / 4, 4) == 0.3275


def test_parallel_views_lose_the_focal_length():
    """Machine-independent: the degenerate sets are far off, the tilted ones close (exact digits are reference)."""
    out = run("parallel_views.py").split("tilt up to")[1:]
    fx = [float(part.split("fx")[1].split()[0]) for part in out]
    assert abs(fx[0] - 500) > 1000 and abs(fx[1] - 500) > 300 and abs(fx[3] - 500) < 10 and abs(fx[4] - 500) < 10
