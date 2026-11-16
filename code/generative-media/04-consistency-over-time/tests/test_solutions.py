"""Every numerical answer in the solutions file, recomputed; the digits of exercise scripts carry the reference mark."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/04-consistency-over-time.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
OUT = HERE / "outputs"


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def ceil(a, b):
    return -(-a // b)


def test_exercises_by_hand():
    rgb = {"red": (0.9, 0.15, 0.1), "green": (0.15, 0.8, 0.2), "blue": (0.2, 0.35, 0.95),
           "yellow": (0.95, 0.85, 0.1), "white": (0.92, 0.92, 0.92)}
    flick = {k: round(0.4 * sum(v) / 3, 3) for k, v in rgb.items()}
    assert flick == {"red": 0.153, "green": 0.153, "blue": 0.2, "yellow": 0.253, "white": 0.368}
    assert round(sum(flick.values()) / 5, 3) == 0.225
    assert (ceil(56, 4), ceil(56, 2)) == (14, 28)
    keys = list(range(0, 71, 7))
    assert len(keys) == 11 and ceil(11 - 2, 6) == 2 and len(keys) - 1 == 10 and 2 + 10 == 12
    assert [(w - 4) / 0.5 + 1 for w in (4, 6, 8)] == [1, 5, 9] and 9 + 1 == 10
    assert 7 * 7 - 1 == 48 and 7 - 1 == 6 and (16 - 4) / 0.5 == 24


def test_exercise_7_fits():
    assert round(0.60 / 0.18, 2) == 3.33
    lo, hi = 1e-6, 2.0
    for _ in range(100):
        g = (lo + hi) / 2
        lo, hi = (g, hi) if ((1 + g) ** 6 - 1) / (g * (2 + g)) < 0.60 / 0.18 else (lo, g)
    e = 0.18 / (2 + g)
    d = [e * ((1 + g) ** n - 1) / g for n in (10, 14)]
    assert (round(g, 3), round(e, 3), round(d[0], 2), round(d[1], 2)) == (0.052, 0.088, 1.11, 1.75)
    blocks = (OUT / "s05_drift.txt").read_text(encoding="utf8")
    assert "extended |  84% 0.18 0.64 |  73% 0.60 0.76 |  63% 0.66 0.64 |  71% 0.68 0.80" in blocks


def test_problem_by_hand():
    for w, first, last, back in ((4, 8, 8, 16), (6, 8, 12, 20), (8, 8, 16, 24)):
        hidden = [t for t in range(40) if 4 <= t / 2 and t / 2 + 4 <= 4 + w]
        assert (hidden[0], hidden[-1], 8 + 2 * w) == (first, last, back)
        assert (back - 7 + 1, back + 1) == (2 * w + 2, 2 * w + 9)
    assert [t for t in range(8) if t / 2 + 4 <= 4] == [0] and 4 - 3.5 == 0.5 and 0.5 / 4 == 1 / 8
    assert 2 + 20 / 2 - (2 + 7 / 2) == 6.5 and [t for t in range(13, 21) if 10 < t / 2 + 4 and t / 2 < 10] == list(
        range(13, 20))
    assert 2 + 24 / 2 == 14

    def window(f, c):
        k = (f - 8) // (8 - c)
        s = 8 + k * (8 - c)
        return k, s, (s - c, s - 1)

    assert window(20, 4) == (3, 20, (16, 19)) and window(20, 6) == (6, 20, (14, 19))
    real = {c: [k for k in range(20) if k * (8 - c) <= c - 1] for c in (4, 6)}
    assert real == {4: [0], 6: [0, 1, 2]}
    assert (8 + 1 * 4 - 1, 8 + 3 * 2 - 1) == (11, 13)
    assert [2 + t / 2 for t in (7, 14, 21)] == [5.5, 9, 12.5] and 14 / 2 + 4 - 10 == 1
    assert (0.4 * 7, 0.6 * 7, 0.5 * 7) == (2.8000000000000003, 4.2, 3.5)
    assert window(56, 4)[0] == 12 and window(60, 4)[0] == 13
    assert (round(11.9 / 14, 2), round(23.9 / 28, 2), round(10.8 / 12, 2)) == (0.85, 0.85, 0.9)
    assert ceil(56, 1) == 56 and round(56 * 0.85) == 48
    assert ceil(56, 8) == 7 and 7 * 24 // 8 == 21 and 7 * (24 // 8) ** 2 == 63
    keys = list(range(0, 64, 3))
    assert len(keys) == 22 and ceil(20, 6) == 4 and keys[2:8] == [6, 9, 12, 15, 18, 21] and len(keys) - 1 == 21
    assert 4 - (2 + 3 / 2 - 2) == 2.5 and 4 + 21 == 25
    # Ten hidden frames: 2w - 7 = 10, a return at 8 + 2w = 25; stride 4 from frames 0 and 4.
    w = 8.5
    assert 2 * w - 7 == 10 and 8 + 2 * w == 25 and 25 + 1 == 26 and round(26 / 8, 2) == 3.25 and (26 / 8) ** 2 > 10
    keys4 = list(range(0, 65, 4))
    assert len(keys4) == 17 and ceil(17 - 2, 6) == 3 and [8 + 4 * i for i in range(6)][-1] == 28
    assert len(keys4) - 1 == 16 and 3 + 16 == 19 and round(19 / 14, 1) == 1.4


def test_solutions_quote_the_numbers():
    for text in ("0.153 for red and green, 0.200 for blue, 0.253 for yellow and 0.368 for white", "0.225",
                 "$\\lceil 56/4 \\rceil = 14$", "$\\lceil 56/2 \\rceil = 28$", "That is 12 windows",
                 "1, 5 and 9 frames for $w = 4, 6, 8$", "10 frames for the widest bar",
                 "$d_6/d_2 = 0.60/0.18 = 3.33$", "$g = 0.052$ and $e = 0.088$", "1.11 and 1.75", "0.66 and 0.68 measured",
                 "48 frames for $k = 7$", "$(16 - 4)/0.5 = 24$ frames", "10, 14 and 18 frames",
                 "17, 21 and 25 frames", "$11.9/14 = 0.85$\\,s", "$23.9/28 = 0.85$\\,s", "$10.8/12 = 0.90$\\,s",
                 "$56 \\times 0.85 = 48$ seconds", "$7 \\times 24/8 = 21$", "$7 \\times (24/8)^2 = 63$",
                 "22 keyframes", "25 windows in all", "19 in all, about 1.4 times", "0.34 against 0.68"):
        assert text in SOL, text


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("dim_flicker.py")
    for line in ("   red: flicker 0.153", " green: flicker 0.153", "  blue: flicker 0.200", "yellow: flicker 0.253",
                 " white: flicker 0.368"):
        assert line in out, line
    out = run("correlated_noise.py")
    for line in ("rho 0.0: flicker 0.688, speed 4.12 px a frame, 99% square frames",
                 "rho 0.5: flicker 0.648, speed 3.48 px a frame, 97% square frames",
                 "rho 0.9: flicker 0.328, speed 1.71 px a frame, 99% square frames",
                 "rho 1.0: flicker 0.000, speed 0.00 px a frame, 100% square frames"):
        assert line in out, line
    out = run("context_noise.py")
    for line in ("noise level 0.0: frames 56-63: 93% square, colour drift 0.60",
                 "noise level 0.1: frames 56-63: 89% square, colour drift 0.59",
                 "noise level 0.2: frames 56-63: 90% square, colour drift 0.62",
                 "noise level 0.3: frames 56-63: 87% square, colour drift 0.68"):
        assert line in out, line
    out = run("anchor_frame.py")
    assert "last 4: frames 56-63: 71% square, colour drift 0.68, speed 0.73 px a frame" in out
    assert "anchor + last 3: frames 56-63: 46% square, colour drift 0.58, speed 0.46 px a frame" in out


def test_solutions_quote_the_script_digits():
    for text in ("flicker 0.688, 0.648, 0.328 and 0.000", "speed 4.12, 3.48, 1.71 and 0.00",
                 "93, 89, 90 and 87\\,\\% square frames", "0.60, 0.59, 0.62 and 0.68",
                 "46\\,\\% square frames against 71\\,\\%", "0.58 against 0.68", "0.46 pixels a frame against 0.73"):
        assert text in SOL, text
