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
SOL = " ".join((ROOT / "parts/generative-media/solutions/10-neural-vocoders.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def test_exercises_by_hand():
    assert min(L for L in range(20) if 2 ** L >= 139) == 8 and min(L for L in range(20) if 2 ** L >= 1600) == 11
    assert (139 - 1, 1600 - 1) == (138, 1599)
    assert 2 ** 8 - 1 == 255 and 2 ** 11 - 1 == 2047  # width 3: 2^(L+1) - 1 after L = 7 and 10 layers
    f = lambda x: math.log1p(255 * x) / math.log(256)  # noqa: E731
    assert (round(math.log(256), 3), round(f(0.01), 4), round(f(0.5), 4)) == (5.545, 0.2285, 0.8757)
    assert round((f(0.01) + 1) / 2 * 255) == 157 and round((f(0.5) + 1) / 2 * 255) == 239
    dec = lambda q: (256 ** abs(2 * q / 255 - 1) - 1) / 255  # noqa: E731
    assert (round(dec(157), 4), round(dec(239), 3)) == (0.0102, 0.497)
    assert round(abs(1 / 128 - 0.01) / 0.01 * 100) == 22 and round(abs(dec(157) - 0.01) / 0.01 * 100) == 2
    pads = {s: ((2 * s - s + 1) // 2, 2 * ((2 * s - s + 1) // 2) - s) for s in (8, 5, 4)}
    assert pads == {8: (4, 0), 5: (3, 1), 4: (2, 0)}
    assert all((10 - 1) * s - 2 * p + 2 * s + q == 10 * s for s, (p, q) in pads.items())
    assert (16000 // 4, 4000 // 5, 800 // 8) == (4000, 800, 100)


def test_problem_by_hand():
    assert round(100 * math.sqrt(0.7 * 0.3 / 719), 1) == 1.7 and round(100 * math.sqrt(0.85 * 0.15 / 655), 1) == 1.4
    assert round(100 * math.sqrt(2 * 0.7 * 0.3 / 719), 1) == 2.4 and round(100 * math.sqrt(2 * 0.85 * 0.15 / 655), 1) == 2.0
    assert [round(a - b, 1) for a, b in ((84.1, 85.0), (83.7, 85.0), (87.6, 85.0), (26.9, 85.0))] == [-0.9, -1.3, 2.6, -58.1]
    assert [round(a - 67.0, 1) for a in (77.1, 81.8)] == [10.1, 14.8]
    assert round(1 / 0.0043, -1) == 230 and round(0.1 / 0.0043) == 23
    assert round(16000 * 92320 / 12.2122 / 1e6) == 121 and round(16000 * 8949 / 0.0043 / 1e9) == 33
    assert round(16000 * 92320 / 1e9, 2) == 1.48 and round(16000 * 8949 / 1e8, 2) == 1.43
    assert round((16000 * 8949 / 0.0043) / (16000 * 92320 / 12.2122)) == 275 and round(92320 / 8949, 1) == 10.3


def test_solutions_quote_the_outputs():
    s11 = out("s11_compare")
    for row in ("Griffin-Lim, 100               0.305            0.21          69.6%             0.2128",
                "WaveNet                        0.634            2.40          23.1%            12.2122",
                "STFT-loss generator            0.533            1.47          74.8%             0.0042",
                "GAN vocoder                    0.506            1.45          76.5%             0.0043"):
        assert row in s11, row
    assert "0.2128 for Griffin--Lim, 12.2122 for the WaveNet, 0.0042" in SOL
    assert "loss fell from 2.46 to 0.89, the generator's rose to 12.6" in SOL and "2.369 at step 500" in SOL
    assert "spectral convergence 2.369" in out("s10_d_wins") and "generator 12.587" in out("s10_d_wins")
    assert "0.683 and a log-mel error of 1.85, against 0.516 and 1.46" in SOL
    assert "spectral convergence 0.540" in out("s08_checkerboard") and "scored 0.541 against 0.540" in SOL
    assert "the L1 generator left 29.2\\,dB short" in SOL and "above 4 kHz -29.2 dB" in out("s06_upsampler")
    assert "128,512 parameters" in out("s04_tiny_wavenet") and "128\\,512 parameters, took 12.2 seconds" in SOL
    for text in ("$L = 8$, a field of 256", "$L = 11$, a field of 2\\,048", "138 and 1\\,599 layers",
                 "= 2^{L+1} - 1$: 255 after 7 layers", "class $\\operatorname{round}(239.2) = 239$",
                 "an error of 22\\,\\%", "an error of 2\\,\\%", "$x = 0.497$", "100 frames become 800, 4\\,000 and 16\\,000",
                 "about 1.7 points at $p = 0.7$ with 719 frames, 1.4 at $p = 0.85$ with 655", "2.4 and 2.0",
                 "loses 0.9 points, the STFT-loss generator 1.3, the GAN vocoder gains 2.6 and the WaveNet loses 58.1",
                 "the two generators gain 10.1 and 14.8", "about a 230th of real time", "with room for 20 times more",
                 "about 121 million a second", "about 33 billion a second: 275 times the rate",
                 "= 1.48 \\times 10^9$", "= 1.43 \\times 10^8$", "10.3 times the work per sample"):
        assert text in SOL, text


@pytest.mark.reference
def test_fast_scripts_print_the_quoted_digits():
    text = run("coverage.py")
    for line in ("stride 8, kernel 16: taps per output position 2 2 2 2 2 2 2 2",
                 "stride 8, kernel 12: taps per output position 2 2 1 1 1 1 2 2",
                 "stride 5, kernel  7: taps per output position 2 1 1 1 2",
                 "stride 4, kernel  6: taps per output position 2 1 1 2"):
        assert line in text, line
    text = run("one_to_many.py")
    for line in ("targets: RMS 0.354", "mean      0.024  0.1244  0.3172     1.4504",
                 "median    0.064  0.1263  0.3162     4.5977", "one tone  0.354  0.2476  0.4099     0.2317"):
        assert line in text, line
    assert "mean & 0.024 & 0.1244 & 0.3172 & 1.4504" in SOL and "one tone & 0.354 & 0.2476 & 0.4099 & 0.2317" in SOL
    text = run("macs.py")
    assert "WaveNet: 128,512 parameters, 92,320 multiply-adds a sample" in text
    assert "Generator: 65,185 parameters, 8,949 multiply-adds a sample" in text
    assert "128\\,512 parameters and 92\\,320 multiply-adds" in SOL and "65\\,185 parameters and 8\\,949" in SOL


@pytest.mark.reference
def test_trained_scripts_print_the_quoted_digits():
    text = run("resolutions.py")
    for line in ("L1         600                  0.909                 2.252",
                 "STFT       600                  0.722                 0.634",
                 "GAN        600                  0.646                 0.605",
                 "STFT       120                  0.447                 0.433"):
        assert line in text, line
    assert "L1 & 0.877, 2.090 & 0.909, 2.252 & 0.848, 1.938" in SOL
    assert "GAN & 0.441, 0.442 & 0.646, 0.605 & 0.490, 0.432" in SOL
    text = run("temperature.py")
    for line in ("sampled, temperature 1: RMS  -20.6 dBFS (original -19.4), spectral convergence 0.631",
                 "temperature 0.7       : RMS  -20.4 dBFS (original -19.4), spectral convergence 0.628",
                 "likeliest class       : RMS  -22.6 dBFS (original -19.4), spectral convergence 0.831"):
        assert line in text, line
    text = run("report_card.py")
    for line in ("Griffin-Lim, 100      S6                           0.26          84.1%",
                 "WaveNet               training speakers            2.30          26.6%",
                 "STFT-loss generator   S6                           1.39          83.7%",
                 "GAN vocoder           training speakers            1.39          81.8%",
                 "GAN vocoder           S6                           1.37          87.6%",
                 "originals, training speakers: vowels right 67.0% of 719 frames",
                 "originals, S6: vowels right 85.0% of 655 frames"):
        assert line in text, line
