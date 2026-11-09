"""Every numerical answer in the solutions file, recomputed."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from lab.accounting import flops, memory_bytes, parameters
from lab.base_model import BASE
from lab.gpt import GPTConfig

HERE = Path(__file__).resolve().parents[1]
SOLUTIONS = " ".join((HERE.parents[2] / "parts/language-models/solutions/12-resource-accounting.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def test_count_config():
    out = script("count_config.py")
    assert "'token': 135168, 'position': 65536, 'attention': 1572864, 'feed_forward': 3153408, 'norms': 6656" in out
    assert "'total': 5068800" in out and "1,992,192; 2 x parameters 1,885,696" in out
    assert "'optimiser': 7542784, 'activations': 57737216, 'total': 72822784" in out and "'total': 65280000" in out
    assert 262_144 - 167_808 + 8_192 + 4_480 - 512 == 1_992_192 - 1_885_696
    assert 2 * (528 * 128 + 128 * 128) == 167_936 and 167_936 - 128 == 167_808
    for number in ("5\\,068\\,800", "106\\,496", "65\\,280\\,000", "72\\,822\\,784"):
        assert number in SOLUTIONS


def test_frozen_backward():
    out = script("frozen_backward.py")
    assert "backward 4,034,920,448  backward / forward 2.000" in out
    assert "backward 138,412,032  backward / forward 0.069" in out
    assert 2 * 1024 * 128 * 528 == 138_412_032 and "138\\,412\\,032, 0.069" in SOLUTIONS


def test_timing_noise_structure():
    out = script("timing_noise.py")
    medians = [float(m) for m in re.findall(r"median ([\d.]+) ms", out)]
    assert len(medians) == 5 and "spread of the medians" in out
    assert "5\\,\\% apart" in SOLUTIONS and "14\\,\\%" in SOLUTIONS


def test_generation_cost():
    out = script("generation_cost.py")
    assert "14,788,886,400 recomputing, about 188,057,600 with a cache" in out
    assert re.search(r"laptop: [\d.]+ ms per token, [\d.]+ GFLOP/s", out)
    assert round(14_788_886_400 / 188_057_600) == 79 and "79 times fewer" in SOLUTIONS
    assert round(3 * 18.0) == 54


def test_six_n():
    rate, seconds = 18.0e9, 1200
    assert round(3 * rate * seconds / 1e13, 1) == 6.5
    assert round(3 * rate * seconds / (6 * 786_432) / 1e6, 1) == 13.7
    assert round(3 * rate * seconds / (6 * 942_848) / 1e6, 1) == 11.5
    assert round(rate * seconds / 1_992_192 / 1e6, 1) == 10.8 and round(10_608 * 1024 / 1e6, 1) == 10.9
    assert round(1 - 6 * 786_432 / (3 * 1_992_192), 2) == 0.21


def test_gpt2_flops():
    out = script("gpt2_flops.py")
    assert "N = 84,934,656; Kaplan's C_forward = 188,743,680; ours with the head and both attention products = 284,812,800" in out
    assert "the head alone: 77,194,752 (27%)" in out
    assert 284_812_800 - 188_743_680 == 96_069_120 == 77_194_752 + 2 * 12 * 1024 * 768


def test_problem():
    P = parameters(BASE)["total"]
    assert 12 * 4 * 128**2 + (2 * 528 + 128 + 9 * 4 + 2) * 128 == P == 942_848
    assert (1056 - 36) / 48 == 21.25
    wide = parameters(GPTConfig(528, 1280, 4, 4, 128))["total"]
    assert wide == 80_207_360 and round(wide / P) == 85 and round(786_432 / P, 2) == 0.83
    assert 24 * 4 * 128**2 == 1_572_864 and 4 * 4 * 128 * 128 == 262_144 and 2 * 128 * 528 == 135_168
    assert 1_572_864 + 262_144 + 135_168 == 1_970_176 == 252_182_528 // 128
    assert flops(BASE, 128)["total"] // 128 - 1_970_176 == 22_016
    assert 16 * P == 15_085_568 and round(math.sqrt(16 * P / (4 * 4 * 8 * 4))) == 172
    per_sequence = memory_bytes(BASE, 2, 128)["total"] - memory_bytes(BASE, 1, 128)["total"]
    assert per_sequence == 7_217_152
    assert memory_bytes(BASE, 295, 128)["total"] < 2**31 < memory_bytes(BASE, 296, 128)["total"]
    assert round(10_608 * 1024 / 3_710_719, 1) == 2.9 and 10_608 * 1024 == 10_862_592
    long = memory_bytes(GPTConfig(528, 128, 4, 4, 2048), 8, 2048)
    assert round(long["total"] / 1e9, 2) == 4.97 and long["activations"] > 0.99 * long["total"] - 2e7
    assert round(flops(GPTConfig(528, 128, 4, 4, 2048), 2048)["total"] / 2048 / flops(BASE, 128)["total"] * 128) == 3
    for number in ("80\\,207\\,360", "1\\,970\\,176", "15\\,085\\,568", "10\\,862\\,592", "4.97 GB", "T \\approx 172"):
        assert number in SOLUTIONS
