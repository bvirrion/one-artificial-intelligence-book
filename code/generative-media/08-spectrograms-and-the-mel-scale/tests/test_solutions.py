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
SOL = " ".join((ROOT / "parts/generative-media/solutions/08-spectrograms-and-the-mel-scale.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def mel(f):
    return 2595 * math.log10(1 + f / 700)


def test_exercises_by_hand():
    assert (16000 / 512, 1000 / 31.25, 512 // 2 + 1) == (31.25, 32, 257)
    assert (round(22050 / 1024, 2), 1024 // 2 + 1) == (21.53, 513)
    assert (1 + 48000 // 160, 1 + (48000 - 512) // 160) == (301, 297)
    assert (round(mel(700), 1), round(mel(3000), 1), round(700 * (10 ** (2000 / 2595) - 1), 1)) == (
        781.2, 1876.5, 3428.7)
    assert (round(mel(2000) - mel(1000), 1), round(round(mel(8000), 1) - round(mel(4000), 1), 1)) == (521.4, 693.9)
    assert round(mel(8000) / 41, 1) == 69.3 and round(521.4 / 69.3, 1) == 7.5 and round(693.9 / 69.3) == 10
    assert (round(521.4 / 1000, 2), round(693.9 / 4000, 2)) == (0.52, 0.17)
    assert 3600 * 16000 * 2 == 115200000 and 1 + 57600000 // 160 == 360001 and 360001 * 40 * 4 == 57600160
    assert [round(40 * math.log10(math.cos(math.pi * h / 800)), 2) for h in (100, 160, 200)] == [-1.38, -3.68, -6.02]
    u = 7.0
    assert math.isclose(1 / (2 * u) - 1 / (4 * (u - 1)) - 1 / (4 * (u + 1)), -1 / (2 * u * (u * u - 1)))
    assert [n // 2 * int(math.log2(n)) for n in (8, 64, 512, 4096)] == [12, 192, 2304, 24576]
    assert round(4096 ** 2 / 24576) == 683


def test_problem_by_hand():
    assert [round(16000 * ms / 1000) for ms in (5, 10, 25, 50, 100)] == [80, 160, 400, 800, 1600]
    assert [round(4 / t) for t in (0.005, 0.010, 0.025, 0.050, 0.100)] == [800, 400, 160, 80, 40]
    assert (round(2 / 115 * 1000, 1), round(2 / 230 * 1000, 1)) == (17.4, 8.7)
    dist = {pair: math.dist(a, b) for pair, a, b in (("ou", (500, 900), (330, 800)), ("ei", (500, 1850), (300, 2250)),
                                                     ("ao", (800, 1250), (500, 900)))}
    assert [round(v) for v in dist.values()] == [197, 447, 461]
    mix = (0.253, 0.130, 0.219, 0.205, 0.193)
    assert round(sum(m * a for m, a in zip(mix, (88.1, 78.8, 74.3, 66.7, 58.2), strict=True)), 1) == 73.7
    se = math.sqrt(0.8 * 0.2 / 2994)
    assert round(se, 4) == 0.0073 and round(100 * math.sqrt(2) * se) == 1
    assert round(100 * math.sqrt(0.16 / 333), 1) == 2.2 and round(81.7 - 73.2, 1) == 8.5


def test_solutions_quote_the_numbers():
    for text in ("$16\\,000/512 = 31.25$\\,Hz", "$1\\,000/31.25 = 32$", "$512/2 + 1 = 257$", "21.53$\\,Hz",
                 "= 301$ frames", "= 297$", "= 781.2$\\,mel", "= 1\\,876.5$\\,mel", "= 3\\,428.7$\\,Hz", "= 521.4$\\,mel",
                 "= 693.9$\\,mel", "= 69.3$\\,mel", "about 7.5 bands", "0.52\\,mel a hertz", "0.17",
                 "= 115\\,200\\,000$ bytes", "57\\,600\\,160$ bytes", "28.8\\,MB", "$-1.38$\\,dB", "$-3.68$",
                 "$-6.02$", "-\\tfrac{1}{2u(u^2 - 1)}", "12, 192, 2\\,304 and 24\\,576", "= 683$ times",
                 "80, 160, 400, 800 and 1\\,600 samples", "800, 400, 160, 80 and 40\\,Hz", "$T > 17.4$\\,ms",
                 "$T > 8.7$\\,ms", "197\\,Hz apart, against 447\\,Hz", "461\\,Hz", "give 73.7\\,\\%",
                 "= 0.0073$, 0.7 points", "= 2.2$ points", "8.5 points"):
        assert text in SOL, text


def test_solutions_quote_the_outputs():
    outs = {p.stem: p.read_text(encoding="utf8") for p in (HERE / "outputs").glob("*.txt")}
    assert "12.346     0.0350     353" in outs["s03_fft_time"] and "the timed ratio was 353" in SOL
    assert "rebuilt magnitude: 0.305" in outs["s12_what_is_lost"] and "to 0.305 of their norm" in SOL
    assert "in 9 of 140 frames" in outs["s10_log_floor"] and "9 silent frames out of 140" in SOL
    assert "shape (257, 136), ours (257, 140)" in outs["s11_against_torch"] and "136 instead of 140" in SOL


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("zero_pad.py")
    for line in ("400-point FFT: bins  40.00 Hz apart, peaks near 1 kHz at 1000 Hz",
                 "4096-point FFT: bins   3.91 Hz apart, peaks near 1 kHz at 1012 Hz",
                 "16384-point FFT: bins   0.98 Hz apart, peaks near 1 kHz at 1010 Hz",
                 "250 ms window,  4096-point FFT: bins   3.91 Hz apart, peaks near 1 kHz at 1000, 1020 Hz"):
        assert line in out, line
    out = run("hop.py")
    for kept in ("-1.3 dB", "-3.7 dB", "-6.0 dB", "keeps nothing"):
        assert kept in out, kept
    out = run("formant_speakers.py")
    assert "S1: f0 115 Hz, median of the largest errors 44 Hz" in out
    assert "S4 /i/: true  354 2655 3540, read  250  469  719, largest error 2821 Hz" in out
    assert "S4 /u/: true  389  944 2714, read  219  438  656, largest error 2058 Hz" in out
    out = run("hann_three.py")
    assert "8.8e-14" in out and "-24.7  -31.1  -37.3  -43.3" in out and "-53.9  -73.5  -92.2 -110.6" in out
    out = run("fft_count.py")
    assert "  4096            24,576       24,576   16,777,216" in out
    out = run("vowels.py")
    for line in ("   10 ms          40           5462  2994  2453           81.7%         87.9%",
                 "    5 ms          40           5462  2994  2453           79.9%         88.9%",
                 "   25 ms          40           5462  2994  2453           73.2%         85.2%",
                 "   50 ms          40           5462  2994  2453           68.1%         78.2%",
                 "  100 ms          40           5462  2994  2453           63.0%         67.6%",
                 "   25 ms          10           5462  2994  2453           78.5%         86.3%",
                 "/a/ 25.3%, /e/ 13.0%, /i/ 21.9%, /o/ 20.5%, /u/ 19.3%",
                 "  /i/:  74.3% right, most often taken for /e/ (24.4%)",
                 "  /u/:  61.4% right, most often taken for /o/ (21.9%)"):
        assert line in out, line


def test_solutions_quote_the_script_digits():
    for text in ("1\\,012\\,Hz with 4\\,096 and 1\\,010\\,Hz with 16\\,384", "at 1\\,000 and 1\\,020\\,Hz",
                 "a median of 44", "2\\,058 to 2\\,821\\,Hz", "$8.8 \\times 10^{-14}$", "6.4, 6.2 and 6.0\\,dB",
                 "19.6, 18.7 and 18.4\\,dB", "10\\,ms on the same speakers, 81.7\\,\\%", "5\\,ms on S6, 88.9\\,\\%",
                 "from 68.1 to 63.0\\,\\%", "from 78.2 to 67.6\\,\\%", "/a/ best, 88.1\\,\\%", "/u/ worst, 58.2\\,\\%",
                 "24.4\\,\\% of /i/ frames", "23.1\\,\\%", "21.9\\,\\%", "78.5, 76.7, 73.2 and 72.5\\,\\%",
                 "2\\,994 frames of the same speakers and 2\\,453 of S6", "gives 73.2 and 85.2\\,\\%"):
        assert text in SOL, text
