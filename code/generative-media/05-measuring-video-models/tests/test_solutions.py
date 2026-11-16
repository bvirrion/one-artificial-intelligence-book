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
SOL = " ".join((ROOT / "parts/generative-media/solutions/05-measuring-video-models.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
OUT = HERE / "outputs"


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=3600, cwd=HERE / "exercises").stdout


def plan(q):
    return math.ceil((2.8 * math.sqrt(q * (1 - q)) / (q - 0.5)) ** 2)


def test_exercises_by_hand():
    per_frame, video, consistency = [1, 2, 3, 5, 4], [1, 4, 5, 3, 2], [2, 1, 5, 4, 3]
    assert sum((a - b) ** 2 for a, b in zip(per_frame, video, strict=True)) == 16
    assert sum((a - b) ** 2 for a, b in zip(consistency, video, strict=True)) == 12
    assert round(1 - 72 / 120, 6) == 0.4 and round(6 * 2 / 120, 6) == 0.1
    assert round(2 * 16.09 / 64, 2) == 0.50 and 32 * 33 // 2 == 528
    assert (plan(0.75), plan(0.6), round(189 / 24)) == (24, 189, 8) and plan(0.7539) == 23
    assert math.isclose(0.75 * 0.7 + 0.25 * 0.3, 0.3 + 0.75 * 0.4)
    nd = [round(n * d, 1) for n, d in ((64, 1.39), (128, 0.60), (256, 0.29), (512, 0.16), (1024, 0.06))]
    assert nd == [89.0, 76.8, 74.2, 81.9, 61.4]
    c = sum(n * d for n, d in ((64, 1.39), (128, 0.60), (256, 0.29), (512, 0.16), (1024, 0.06))) / 5
    assert round(c, 1) == 76.7 and round(c / 64, 2) == 1.20 and round(c / 128, 2) == 0.60
    assert (round(3.29 - 1.20, 2), round(3.17 - 1.20, 2), round(2.34 - 0.60, 2), round(2.63 - 0.60, 2)) == (
        2.09, 1.97, 1.74, 2.03)


def test_problem_by_hand():
    assert (round(0.12 / 0.02), round(2.73 / 0.02, 1), round(3.61 / 0.03), round(2.07 / 0.03)) == (6, 136.5, 120, 69)
    assert round(1.62 / 0.03) == 54
    sd = math.sqrt(0.11 ** 2 + 0.13 ** 2)
    assert round(sd, 2) == 0.17 and 6900 < 1024 * (sd / 0.065) ** 2 < 7100
    assert round(0.35 / 0.60, 2) == 0.58
    assert round(0.7 * 0.75 + 0.3 * 0.15, 2) == 0.57 and round((2.8 * math.sqrt(0.57 * 0.43) / 0.07) ** 2, 1) == 392.2
    a = (1 + math.sqrt(0.66)) / 2
    assert round(a, 3) == 0.906 and round(a ** 2 + (1 - a) ** 2, 2) == 0.83 and round(1 - a, 3) == 0.094
    q = 0.094 + 0.75 * (1 - 2 * 0.094)
    assert round(q, 3) == 0.703 and round((2.8 * math.sqrt(q * (1 - q)) / (q - 0.5)) ** 2, 1) == 39.7
    assert plan(0.85) == 9 and 40 * 2 == 80


def test_solutions_quote_the_numbers():
    for text in ("$\\sum d_i^2 = 16$", "$\\sum d_i^2 = 12$", "$1 - 72/120 = 0.4$", "$6 \\cdot 2/120 = 0.1$",
                 "that is 0.50, about a third of the 1.39", "528 numbers", "= 24$ comparisons",
                 "= 189$: a ratio of 8", "$c = 76.7$", "$3.29 - 1.20 = 2.09$", "$3.17 - 1.20 = 1.97$",
                 "they are 1.74 and 2.03", "$2.07 - 1.94 = 0.13$", "$\\sqrt{0.11^2 + 0.13^2} = 0.17$",
                 "about 7\\,000 clips", "$w = 0.35/0.60 = 0.58$", "= 392.2$: 393 comparisons", "$a = (1 + \\sqrt{0.66})/2 = 0.906$",
                 "$p = 0.094$", "= 39.7$: 40 comparisons", "\\rceil = 9$ comparisons", "$0.12/0.02 = 6$",
                 "$2.73/0.02 = 136.5$", "$3.61/0.03 = 120$", "$2.07/0.03 = 69$", "54 times"):
        assert text in SOL, text


def test_solutions_quote_the_outputs():
    outs = {p.stem: p.read_text(encoding="utf8") for p in OUT.glob("*.txt")}
    assert "1024 |   0.06 +-  0.02    2.09 +-  0.11    1.95 +-  0.13" in outs["s07_sample_size"]
    assert "motion distance 0.46" in outs["s04_motion"] and "motion distance 0.29" in outs["s04_motion"]
    assert "rater noise 0.0: win rate 0.75" in outs["s10_rater_noise"]
    assert "real over latent   : motion rule  69%" in outs["s09_rater"]


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("kid_sample_size.py")
    assert "trace of their covariance: 16.09" in out
    assert "64 clips, KID x 1000: real  113.49 +- 330.35, video  380.42 +- 293.18, latent  675.03 +- 401.33" in out
    assert "2048 clips, KID x 1000: real   -2.80 +-  0.00, video  261.61 +-  0.00, latent  526.47 +-  0.00" in out
    out = run("shuffled.py")
    assert "shuffled: per-frame  0.02, video   1.62, motion 1.46, consistency 0.986" in out
    out = run("colour_encoder.py")
    for line in ("   frozen: video distance, full features   3.61, colour features   0.23",
                 "per-frame: video distance, full features   6.52, colour features   9.22",
                 "    video: video distance, full features   2.07, colour features   3.15",
                 "   latent: video distance, full features   1.94, colour features   6.39"):
        assert line in out, line


def test_solutions_quote_the_script_digits():
    for text in ("real $113 \\pm 330$", "$380 \\pm 293$", "$675 \\pm 401$", "real $-2.80$", "261.61", "526.47",
                 "a video distance of 1.62, a motion distance of 1.46 and a consistency of 0.986",
                 "the frozen clip 0.23, the frame model 9.22, chapter~2's model 3.15 and chapter~3's 6.39"):
        assert text in SOL, text
