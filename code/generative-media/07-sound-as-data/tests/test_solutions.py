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
SOL = " ".join((ROOT / "parts/generative-media/solutions/07-sound-as-data.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def db(x):
    return 10 * math.log10(x)


def test_exercises_by_hand():
    assert 11025 - 7000 == 4025 and 2 * 7 == 14
    assert 60 * 16000 * 2 == 1920000 and 60 * 48000 * 3 * 2 == 17280000 and 17280000 // 1920000 == 9
    assert round(20 * math.log10(1 / math.sqrt(3)), 2) == -4.77
    assert round(-10.7 - -16.5, 1) == 5.8
    assert round(-20 + 4.77 + 6.02 * 8, 2) == 32.93 and round(-14.63 + 4.77 + 6.02 * 8, 2) == 38.30
    assert abs(db(1.5 * 4**8) - (6.02 * 8 + 1.76)) < 0.01 and round(6.02 * 8 + 1.76, 2) == 49.92
    assert (round(7.78 - 2.49, 2), round(6.44 - 2.49, 2), round(13.80 - 9.56, 2), round(12.81 - 9.56, 2)) == (
        5.29, 3.95, 4.24, 3.25)


def test_problem_by_hand():
    assert [f / 2 for f in (8, 11.025, 16, 22.05)] == [4, 5.5125, 8, 11.025]
    assert 2 * 7.5 == 15 and round(-3.33 - -20.00, 2) == 16.67
    assert [round(-31.4 + 4.77 + 6.02 * b, 1) for b in (8, 6, 10)] == [21.5, 9.5, 33.6]
    assert round(20 + 31.4 - 4.77, 2) == 46.63 and math.ceil(46.63 / 6.02) == 8 and round(46.63 / 6.02, 2) == 7.75
    assert 3600 * 16000 * 2 == 115200000 and 3600 * 16000 == 57600000
    assert round(20 + 46.4 - 4.77, 2) == 61.63 and math.ceil(61.63 / 6.02) == 11 and round(61.63 / 6.02, 2) == 10.24
    assert round(db(3), 2) == 4.77 and round(21.5 - 4.8, 1) == 16.7 and -31.4 + 4.77 + 6.02 * 9 - 4.77 > 20
    assert round(33.55 - 32.93, 2) == 0.62


def test_solutions_quote_the_numbers():
    for text in ("$11\\,025 - 7\\,000 = 4\\,025$\\,Hz", "$2 \\cdot 7 = 14$\\,kHz", "$60 \\cdot 16\\,000 \\cdot 2 = 1\\,920\\,000$",
                 "$60 \\cdot 48\\,000 \\cdot 3 \\cdot 2 = 17\\,280\\,000$", "is 9 times the first",
                 "$20 \\log_{10}(1/\\sqrt 3) = -4.77$\\,dBFS", "gains 5.8\\,dB", "should have 32.93\\,dB",
                 "should have 38.30", "the ceiling costs 3.95\\,dB of the 5.29\\,dB at 1 bit and 3.25 of the 4.24",
                 "4, 5.5125, 8 and 11.025\\,kHz", "$2 \\cdot 7.5 = 15$\\,kHz", "a crest factor of 16.67\\,dB",
                 "21.5\\,dB at 8 bits, 9.5\\,dB at 6 and 33.6\\,dB at 10", "= 46.63$, so $b \\geq 7.75$: 8 bits",
                 "115\\,200\\,000$ bytes", "57.6\\,MB", "= 61.63$, $b \\geq 10.24$: 11 bits",
                 "$21.5 - 4.8 = 16.7$\\,dB", "larger by 0.6\\,dB"):
        assert text in SOL, text


def test_solutions_quote_the_outputs():
    outs = {p.stem: p.read_text(encoding="utf8") for p in (HERE / "outputs").glob("*.txt")}
    assert "uniform noise: RMS  -4.78 dBFS" in outs["s09_level"] and "-4.78" in SOL
    assert "38 wrapped" in outs["s11_int_overflow"] and "64621" in outs["s11_int_overflow"]
    assert "38 samples wrapped and the largest jump was 64\\,621 codes" in SOL
    assert "(3.10%)" in outs["s10_clip"] and "3\\,\\% of samples" in SOL


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("resample_speech.py")
    for line in ("16 kHz original:  -16.5 dB", "every other sample:  -10.7 dB", "lab.audio.resample:  -16.5 dB"):
        assert line in out, line
    out = run("speech_bits.py")
    assert "RMS -20.00 dBFS, SNR at 8 bits 33.92 dB" in out and "RMS -14.63 dBFS, SNR at 8 bits 39.23 dB" in out
    out = run("soft_clip.py")
    assert "hard clip: energy above 4 kHz  -22.8 dB, peak 1.000" in out
    assert "tanh: energy above 4 kHz  -22.3 dB, peak 0.973" in out
    out = run("ceiling.py")
    for line in ("   1           2.49 dB    6.44 dB       7.78 dB", "   2           9.56 dB   12.81 dB      13.80 dB",
                 "   8          49.12 dB   49.79 dB      49.92 dB", "two's complement: [-1.0, 0.0]"):
        assert line in out, line
    out = run("sinc.py")
    for k, e in ((4, "5.05e-02"), (16, "5.52e-03"), (64, "4.90e-03"), (256, "4.13e-04"), (1024, "2.77e-04")):
        assert f"K = {k:5d}: largest error {e}" in out
    out = run("budget.py")
    for line in ("      s    1.5%    1.9%    9.6%   60.1%      -19.4", "      t   17.2%   23.3%   40.4%   87.4%      -28.2",
                 "      f   20.1%   35.9%   51.9%   84.1%      -24.7", "      p   90.9%   98.5%   99.6%  100.0%      -31.4",
                 "      a  100.0%  100.0%  100.0%  100.0%      -16.1", "speech: RMS -20.00 dBFS, peak -3.33 dBFS",
                 " 8 bits: SNR  33.55 dB"):
        assert line in out, line


def test_solutions_quote_the_script_digits():
    for text in ("$-16.5$\\,dB in 3 to 4\\,kHz", "$-10.7$\\,dB after keeping", "measures 33.92", "measures 39.23",
                 "$-22.8$\\,dB of the energy above 4\\,kHz", "$\\tanh$ leaves $-22.3$\\,dB", "a peak of 0.973",
                 "2.49\\,dB for these levels and 6.44\\,dB", "9.56, 12.81 and 13.80", "49.12 and 49.79",
                 "$5.05 \\times 10^{-2}$", "$5.52 \\times 10^{-3}$", "$4.90 \\times 10^{-3}$", "$4.13 \\times 10^{-4}$",
                 "$2.77 \\times 10^{-4}$", "9.6\\,\\% of its energy below 4\\,kHz", "9.6\\,\\% of /s/, 40.4\\,\\% of /t/ and 51.9",
                 "60.1\\,\\%", "/p/, at $-31.4$\\,dBFS", "/a/ is the loudest, at $-16.1$", "RMS $-20.00$\\,dBFS and peak $-3.33$",
                 "measures 33.55"):
        assert text in SOL, text
