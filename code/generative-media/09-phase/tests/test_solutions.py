"""Every numerical answer in the solutions file, recomputed; the digits of exercise scripts carry the reference mark."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/09-phase.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_exercises_by_hand():
    assert [round(wrap(2 * math.pi * f / 100), 3) for f in (1000, 1025, 1110, 1010)] == [0.0, 1.571, 0.628, 0.628]
    assert round((0.628 / (2 * math.pi) + 10) * 100) == 1010 and 2 * 16000 / 400 == 80
    assert 140 * (2 * 257 - 2) == 71680 and round(71680 / 22264, 2) == 3.22 and round(35980 / 22264, 2) == 1.62
    assert 1 + 22264 // 300 == 75 and 75 * 257 == 19275 and round(19275 / 22264, 2) == 0.87
    assert (round(3 / 8 * 3, 3), round(3 / 8 * 8, 3), round(math.exp(-2), 2)) == (1.125, 3.0, 0.14)
    assert round(math.acos(0.5) / (2 * math.pi), 4) == round(1 / 6, 4)


def test_problem_by_hand():
    assert round(math.sqrt(0.72 * 0.28 / 2994), 4) == 0.0082
    assert round(73.2 - 68.7, 1) == 4.5 and round(73.2 - 69.9, 1) == 3.3 and round(73.2 - 72.0, 1) == 1.2
    assert round((73.2 - 72.3) / 0.82, 1) == 1.1 and round((73.2 - 72.8) / 0.82, 1) == 0.5
    assert 200 * 30 == 6000 and (50 * 30, 100 * 30) == (1500, 3000)
    assert round(math.log(10 ** (-5 / 20)), 2) == -0.58


def test_solutions_quote_the_numbers():
    for text in ("wraps to $\\pi/2 = 1.571$", "a multiple of $f_s / h = 100$\\,Hz", "from 920 to 1\\,080\\,Hz",
                 "= 1\\,010$\\,Hz", "$140 \\cdot 512 = 71\\,680$, 3.22 per sample", "$257 \\cdot 140 = 35\\,980$",
                 "1.62 per sample", "= 75$ frames", "$75 \\cdot 257 = 19\\,275$ magnitudes, 0.87 per sample",
                 "is $4 \\cdot \\tfrac38 = \\tfrac32$", "$\\tfrac34 + \\tfrac14\\cos 2\\theta$, between 0.5 and 1",
                 "$\\mathbb{E}\\cos = e^{-2} = 0.14$", "a sixth of its period", "about 0.8 points",
                 "only 4.5 points lower", "loses 3.3 points", "loses 1.2 after 100 iterations",
                 "about 1.1 standard errors", "about 0.5", "6\\,000 STFTs", "between 1\\,500 and 3\\,000",
                 "$\\ln 10^{-5/20} = -0.58$", "Chance, guessing at random among five vowels, is 20\\,\\%"):
        assert text in SOL, text


def test_solutions_quote_the_outputs():
    outs = {p.stem: p.read_text(encoding="utf8") for p in (HERE / "outputs").glob("*.txt")}
    assert "per sample of signal: 3.23" in outs["s06_inconsistent"] and "printed 3.23" in SOL
    assert "plain 0.0767, fast 0.0480" in outs["s11_fast_gl"]
    assert "after 100: 0.0940" in outs["s07_griffin_lim"] and "plain Griffin--Lim's 0.0943" in SOL
    assert "iteration 100: spectral convergence 0.0943" in outs["s07_griffin_lim"]


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("ola_squares.py")
    for line in ("   50     4.0000   4.0000       3.0000   3.0000", "  100     2.0000   2.0000       1.5000   1.5000",
                 "  133     1.5023   1.5045       1.1273   1.1284", "  200     1.0000   1.0000       0.5000   1.0000"):
        assert line in out, line
    assert "1.1273 to 1.1284" in SOL
    out = run("gl_starts.py")
    for line in ("random, seed 1                            0.0969        -2.64 dB",
                 "random, seed 3                            0.0900        -3.36 dB",
                 "random, seed 4                            0.0918        -3.45 dB",
                 "zero phase                                0.0896        -2.40 dB",
                 "true phase + noise 0.1                    0.0012        35.64 dB",
                 "true phase + noise 0.5                    0.0071        20.42 dB",
                 "true phase + noise 1.0                    0.0194        12.41 dB",
                 "true phase + noise 2.0                    0.0971        -1.33 dB"):
        assert line in out, line
    assert "between 0.0900 and 0.0969" in SOL and "between $-3.45$ and $-2.64$\\,dB" in SOL
    out = run("gl_hop.py")
    for line in ("   50     87.5%                    5.15                 0.1237        -1.97 dB",
                 "  100     75.0%                    2.57                 0.0879        -2.40 dB",
                 "  160     60.0%                    1.62                 0.0940        -2.76 dB",
                 "  300     25.0%                    0.87                 0.0167        -3.72 dB"):
        assert line in out, line
    out = run("momentum.py")
    for line in ("    0.00     0.1571      0.0943       0", "    0.90     0.0927      0.0552       0",
                 "    0.99     0.1005      0.0558       0", "    1.00     0.1020      0.0562       0",
                 "    1.10     0.1451      0.1035      37", "    1.50     0.1828      0.1672      46"):
        assert line in out, line
    out = run("shift_snr.py")
    for line in ("   1        4.40 dB         4.40 dB                 0.0035",
                 "   2        4.08 dB         4.08 dB", "   4        1.55 dB         1.55 dB",
                 "   8       -1.85 dB        -1.85 dB", "  16       -3.36 dB        -3.36 dB",
                 "  80       -3.75 dB        -3.75 dB                 0.2324",
                 " 160       -3.55 dB        -3.55 dB                 0.0000",
                 "power-weighted mean frequency: 971 Hz",
                 "above 3 kHz: 10.7% of the power, 90.5% of the error of a 1-sample shift"):
        assert line in out, line
    out = run("phase_worth.py")
    for line in ("30 test utterances, 2994 vowel frames",
                 "true phase                                0.0000            73.2%",
                 "random phase                              0.5999            68.7%",
                 "plain  10                                 0.1910            69.7%",
                 "plain  25                                 0.1450            70.4%",
                 "plain  50                                 0.1109            71.4%",
                 "plain 100                                 0.0787            72.0%",
                 "plain 200                                 0.0546            72.3%",
                 "fast  10                                  0.1377            70.8%",
                 "fast  25                                  0.0774            71.5%",
                 "fast  50                                  0.0514            72.2%",
                 "fast 100                                  0.0352            72.8%",
                 "fast 200                                  0.0288            72.8%",
                 "log-mel, plain 100                        0.2999            69.9%"):
        assert line in out, line
