"""Every numerical answer in the solutions file, recomputed; the digits of exercise scripts carry the reference mark."""
import csv
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/03-spacetime-patches.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
TIME = ROOT / "figdata/generative-media/03-spacetime-patches/measured_time.csv"


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def test_exercises_by_hand():
    assert 96 * 64 + 64 == 6208 and 768 * 768 + 768 == 590_592
    assert 8 * 3 * 16 * 16 == 6144 and 6144 // 256 == 24 and 2048 // 64 == 32 and 512 * 3 / 16 == 96
    assert 64 ** 2 == 4096 and 256 ** 2 == 65_536
    assert 4 * 64 ** 2 == 16_384 and 64 * 4 ** 2 == 1024 and (2 * 16_384 + 2 * 1024) / 4 == 8704
    assert round(65_536 / 8704, 1) == 7.5
    assert 3 * 256 ** 2 == 196_608 and 448 ** 2 == 200_704 and 256 ** 2 + 128 ** 2 + 64 ** 2 == 86_016
    assert round(100 * 86_016 / 200_704) == 43 and 3 * 256 == 768
    assert 7 * 1.25 == 8.75
    s = 16.29
    assert round(s / (1 + s), 3) == 0.942 and round(1 - 0.942, 3) == 0.058


def test_problem_by_hand():
    assert (8 // 2) * (16 // 4) ** 2 == 64 and (8 // 2) * (16 // 2) ** 2 == 256
    assert 60 * 24 == 1440 and 1440 // 4 * (720 // 16) * (1280 // 16) == 1_296_000
    assert 8 ** 3 == 512 and 512 * 3 / 16 == 96
    T = 180 * 3600
    assert T == 648_000 and f"{T * T:.2e}" == "4.20e+11" and f"{4 * T * T:.2e}" == "1.68e+12"
    fact = 180 * 3600 ** 2 + 3600 * 180 ** 2
    assert f"{180 * 3600 ** 2:.2e}" == "2.33e+09" and f"{3600 * 180 ** 2:.2e}" == "1.17e+08"
    assert f"{fact:.2e}" == "2.45e+09" and round(T * T / fact) == 171
    assert 1440 * 32 == 46_080 and 1440 // 2 * 16 == 11_520 and 180 * 16 == 2880 and 360 * 16 == 5760
    assert 8 / 16 == 0.5 and 1.5 * 7 / 2 == 5.25 and 7 * 1.0 == 7


def test_problem_from_the_measured_times():
    rows = {int(r["frames"]): r for r in csv.DictReader(TIME.open())}
    j32, j64 = float(rows[32]["joint_ms"]), float(rows[64]["joint_ms"])
    f32, f64 = float(rows[32]["factorised_ms"]), float(rows[64]["factorised_ms"])
    assert (f"{j32:.1f}", f"{j64:.1f}", f"{f32:.1f}", f"{f64:.1f}") == ("115.5", "435.2", "17.4", "28.9")
    assert (round(j64 / j32, 1), round(f64 / f32, 1)) == (3.8, 1.7)
    beta = (j64 - 2 * j32) / (2048 ** 2 - 2 * 1024 ** 2)
    alpha = (j32 - beta * 1024 ** 2) / 1024
    assert f"{beta:.2e}" == "9.73e-05" and round(alpha, 4) == 0.0132
    T = (-alpha + math.sqrt(alpha ** 2 + 4 * beta * 3000)) / (2 * beta)
    assert int(T) == 5484 and int(T / 32) == 171 and int(T / 8) == 685 and T / 32 / 24 < 8
    assert round(20 * (alpha * 2880 + beta * 2880 ** 2) / 1000) == 17
    assert 20 * (alpha * 5760 + beta * 5760 ** 2) / 1000 > 60


def test_solutions_quote_the_numbers():
    for text in ("6\\,208", "590\\,592", "$512 \\times 3/16 = 96$", "$8\\,704$, 7.5 times fewer", "196\\,608",
                 "200\\,704", "86\\,016", "43\\,\\%", "$t^\\ast = 0.942$", "16.29", "6\\,\\%",
                 "$T = 5\\,484$ tokens", "171 frames", "685", "171 times fewer", "$1.68 \\times 10^{12}$ bytes",
                 "115.5 to 435.2", "a factor of 3.8", "17.4 to 28.9", "a factor of 1.7", "about 17 seconds",
                 "takes 14.08 seconds and the latent models 1.27 to 1.41: a factor of 10 to 11"):
        assert text in SOL, text


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("embed_params.py")
    assert "formula 6,208, PyTorch 6,208" in out and "formula 590,592, PyTorch 590,592" in out
    out = run("pack_cost.py")
    assert "196,608 scores" in out and "200,704 scores" in out and "86,016 scores" in out
    assert "useful share: padded 44%, packed full 43%" in out
    out = run("causal_conv.py")
    assert "ordinary: change per output frame 0.00 0.00 0.00 0.00 1.21 1.16 1.13 0.00" in out
    assert "causal: change per output frame 0.00 0.00 0.00 0.00 0.00 1.33 1.25 1.01" in out
    out = run("snr_time.py")
    assert "std 1.00, signal = noise at t* = 0.500, 10 of 20 steps" in out
    assert "std 16.29, signal = noise at t* = 0.942, 2 of 20 steps" in out
    out = run("fast_squares.py")
    for line in ("ae2: root mean square error 0.089, track error median 0.15 px, 89% square frames",
                 "ae4: root mean square error 0.107, track error median 0.12 px, 75% square frames",
                 "ae8: root mean square error 0.119, track error median 0.12 px, 75% square frames",
                 "ae2: root mean square error 0.102, track error median 0.19 px, 85% square frames",
                 "ae4: root mean square error 0.145, track error median 0.19 px, 67% square frames",
                 "ae8: root mean square error 0.157, track error median 0.19 px, 61% square frames"):
        assert line in out, line
    out = run("inflate_embed.py")
    assert "inflation: still clip vs image model 6.6e-07; moving clip vs frame 0 1.89, vs mean of frames 3.6e-07" in out
    assert "central frame: still clip vs image model 0.0e+00; moving clip vs frame 0 0.00" in out


def test_solutions_quote_the_script_digits():
    for text in ("(1.21, 1.16, 1.13)", "(1.33, 1.25, 1.01)", "from 0.089 to 0.102", "from 89\\,\\% to 85\\,\\%",
                 "from 0.107 to 0.145", "from 75\\,\\% to 67\\,\\%", "from 0.119 to 0.157", "from 75\\,\\% to 61\\,\\%"):
        assert text in SOL, text


def test_solution_times_match_the_output():
    out = (HERE / "outputs/s08_latent_diffusion.txt").read_text(encoding="utf8")
    assert "64 clips in 1.27 s" in out and "64 clips in 1.41 s" in out and "64 clips in 14.08 s" in out
