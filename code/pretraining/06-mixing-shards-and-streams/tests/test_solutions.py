"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/06-mixing-shards-and-streams.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def rho(L, M):
    a = math.exp(-L / M)
    return (1 - a) / (1 + a)


def rho_bar(L, M):
    """rho averaged over the reader's position in its current shard."""
    ell = L / M
    first = (ell - 2 * (1 - math.exp(-ell)) + (1 - math.exp(-2 * ell)) / 2) / ell
    return first + rho(L, M) * (1 - math.exp(-2 * ell)) / (2 * ell)


def test_exercises():
    assert 15e12 * 2 / 1e12 == 30 and 15e12 * 4 / 1e12 == 60 and 200_000 >> 16 == 3 and 128_256 >> 16 == 1
    assert int(np.array([70_000]).astype(np.uint16)[0]) == 4464
    assert round(1 - (1 - 0.0254) ** 8, 3) == 0.186
    assert round(math.sqrt(4000 * 0.1 * 0.9)) == 19
    assert [round(2000 * 1.6 / n, 1) for n in (511, 50)] == [6.3, 64.0]
    assert [round(rho_bar(L, 1024) + (1 - rho_bar(L, 1024)) * 0.22, 3) for L in (63, 511, 4095)] == [0.244, 0.386, 0.809]
    assert 1024 * 65 * 2 == 133_120 and 1024 * 4 * 8 == 32_768
    kc, tc, kb, tb = 0.996, -7.04, -2.121, -0.24
    assert round(kc * tc, 3) == -7.012 and round(kb * tb, 3) == 0.509 and round(tb - tc, 2) == 6.80

    def best(a):
        w = math.log(a * kb * tb / -(kc * tc)) / (tc - tb)
        lc, lb = 2.818 + kc * math.exp(tc * w), 5.477 + kb * math.exp(tb * w)
        return round(w, 3), round((lc + a * lb) / (1 + a), 3)

    assert best(6) == (0.122, 3.392) and best(1) == (0.386, 3.214)
    means = [round((c + 6 * b) / 7, 3) for c, b in ((3.521, 3.374), (3.305, 3.420), (3.066, 3.449))]
    assert means == [3.395, 3.404, 3.394]
    assert round(2.876 - 2.373, 2) == 0.50 and round(2.986 - 2.482, 2) == 0.50
    assert round(3.441 - 3.185, 2) == 0.26 and round(2.792 - 2.038, 2) == 0.75 and round(3.553 - 3.420, 2) == 0.13
    assert 0.4 * 32_000 == 12_800 and round(12_800 / 2094, 1) == 6.1
    assert max(abs(a - b) for a, b in zip((3.522, 3.536, 3.949, 3.583, 3.571, 3.154),
                                           (3.549, 3.541, 3.943, 3.575, 3.565, 3.163), strict=True)) < 0.03


def test_problem():
    S = 1e12 / (1024 * 4096)
    assert 1024 * 4096 == 4_194_304 and round(S, 1) == 238_418.6
    n = {"web": 600e9, "code": 150e9, "books": 40e9, "papers": 25e9, "encyclopedia": 8e9}
    w = {"web": 0.60, "code": 0.20, "books": 0.08, "papers": 0.08, "encyclopedia": 0.04}
    assert [round(v / 4096) for v in n.values()] == [146_484_375, 36_621_094, 9_765_625, 6_103_516, 1_953_125]
    assert [math.ceil(v / 2**28) for v in n.values()] == [2236, 559, 150, 94, 30]
    epochs = {d: w[d] * 1e12 / n[d] for d in n}
    assert [round(e, 2) for e in epochs.values()] == [1.0, 1.33, 2.0, 3.2, 5.0]
    assert [round(S / e) for e in epochs.values()] == [238_419, 178_814, 119_209, 74_506, 47_684]
    assert 2**28 // 4096 == 65_536
    assert [round(rho(511, M), 3) for M in (256, 1024)] == [0.761, 0.244]
    assert [round(rho(511, M) + (1 - rho(511, M)) * 0.22, 3) for M in (256, 1024, 4096, 16384)] == [
        0.813, 0.411, 0.269, 0.232]
    assert [round(rho_bar(511, M), 3) for M in (256, 1024)] == [0.567, 0.213]
    assert [round(rho_bar(511, M) + (1 - rho_bar(511, M)) * 0.22, 3) for M in (256, 1024)] == [0.662, 0.386]
    assert 50 * 65_536 == 3_276_800 and rho(65_536, 3_276_800) < 0.01
    assert round(3_276_800 * 4097 * 2 / 1e9, 2) == 26.85 and round(3_276_800 * 16 / 1e6, 1) == 52.4
    assert round(0.6 / 0.96, 3) == 0.625 and round(0.2 / 0.96, 4) == 0.2083 and round(0.08 / 0.96, 4) == 0.0833
    before = S / 5  # steps until encyclopedia runs out
    left = 25e9 - 0.08 * before * 4_194_304
    assert round(left / 1e9, 3) == 9.0 and round(0.08 / 0.96 * 4_194_304) == 349_525
    assert round(left / (0.08 / 0.96 * 4_194_304)) == 25_749 and round(before + 25_749.3) == 73_433
    assert round(73_433 / S, 2) == 0.31
    assert 4 * 8e9 / 1e12 == 0.032 and round(0.608 * 1e12 / 600e9, 3) == 1.013 and round(S / (0.608 / 0.6)) == 235_281
    assert round(0.208 * 1e12 / 150e9, 2) == 1.39 and round(S / 4) == 59_605


def test_numbers_are_in_the_solutions():
    for s in ("30\\,TB", "60\\,TB", "70\\,000 becomes 4\\,464", "0.186", "$400 \\pm 19$", "64 times",
              "0.244, 0.386 and 0.809", "133\\,120 bytes", "32\\,768 as references", "$w^\\ast = 0.122$",
              "mean 3.214", "3.395, 3.404 and 3.394", "238\\,419 steps", "146\\,484\\,375", "2\\,236, 559, 150, 94 and 30",
              "178\\,814", "74\\,506", "47\\,684", "= 65\\,536$ windows", "0.813 against 0.655",
              "0.411 against 0.386", "0.269 against 0.265", "0.232 against 0.227", "$\\bar\\rho = 0.567$",
              "= 3\\,276\\,800$ windows", "26.85", "52.4\\,MB", "73\\,433", "0.0833", "349\\,525", "235\\,281", "59\\,605",
              "ends at 2.882", "2.038 against 2.792 at 12.23", "from 0.26 at 2.42 to 0.75 at 12.23", "0.13 above", "$0.4 \\times 32\\,000 = 12\\,800$"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("temperature.py")
    assert "math ends its first epoch at step 3,749" in out and "code ends its first epoch at step 1,752" in out
    assert "code 0.112" in out and "code 1.71; code ends its first epoch at step 1,172" in out
    assert "quant 0.20 code 2.18; code ends its first epoch at step 916" in out and "quant 0.249" in out
    out = run("ranks.py")
    assert "world 2: code shards per rank [3, 2], code windows [1072, 1022], first epoch of code ends at step [670, 639]" in out
    assert "code windows [561, 511, 511, 511], first epoch of code ends at step [351, 319, 319, 319]" in out
    assert "code windows [511, 511, 511, 511, 50]" in out and "world 8: ValueError" in out
    out = run("check_mixer.py")
    assert "0.322 0.553 0.217 0.0254 0.204 0.721 0.0663 0.417   pass" in out
    assert "0.685 0.663 0.453 0.0257 0.168 1.79e-40 1.16e-93 1.46e-93   FAIL" in out
    out = run("shard_size.py")
    assert "944 shards, P(same domain) 0.241" in out and "122 shards, P(same domain) 0.378" in out
    assert "18 shards, P(same domain) 0.784" in out and "133,120 bytes of tokens, or 32,768 bytes" in out


@pytest.mark.reference
def test_exercise_training_runs():
    out = run("same_order.py")
    assert " 2000     0.393     3.144     3.522     3.536     3.949     3.583     3.571     3.154     2.876" in out
    assert " 2000     0.393     3.139     3.549     3.541     3.943     3.575     3.565     3.163     2.882" in out
    out = run("repeat_code.py")
    for row in ("   400    1.21     3.212     3.656", "  2000    6.11     2.373     2.876", "   400    2.42     3.185     3.441",
                "  1000    6.11     2.482     2.986", "  1600    9.80     2.108     2.823", "  1800   11.02     2.128     2.793",
                "  2000   12.23     2.038     2.792"):
        assert row in out, row
