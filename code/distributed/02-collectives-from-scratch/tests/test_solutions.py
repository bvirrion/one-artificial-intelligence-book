"""Every number the solutions print, recomputed along the printed path."""
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/02-collectives-from-scratch.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          cwd=HERE).stdout


MODEL = script("which_allreduce.py")


def test_exercise_1():
    assert math.ceil(math.log2(8)) == 3 and math.ceil(math.log2(1000)) == 10
    assert "999 rounds and $999n$" in SOL and "3 and 10" in SOL


def test_exercise_3():
    assert "P = 8, 4 kB: star 4.2 ms, doubling 0.9 ms, ring 3.587 ms" in MODEL
    assert "P = 8, 64 MB: star 1.12e+04 ms, doubling 2401 ms, ring 1404 ms" in MODEL
    assert "the star takes 4.2\\,ms, recursive doubling 0.9\\,ms and the ring 3.59\\,ms" in SOL
    assert "the star takes 11.2\\,s, recursive doubling 2.40\\,s and the ring 1.40\\,s" in SOL


def test_exercise_5():
    text = script("arrival_order.py")
    assert "24 orders, 12 distinct results" in text and "12 distinct results for the 24 orders" in SOL
    assert "at most: 110,131 of 250,000" in text and "Up to 110\\,131 of the 250\\,000 elements" in SOL
    assert "difference from the rank-order sum: 9.54e-07" in text and "$9.5 \\times 10^{-7}$" in SOL
    assert "magnitude of the sum: 9.98" in text


def test_exercise_7_prediction():
    beta = 1 / 8.2e6
    assert [f"{1000 * 6 * (250e-6 + n * beta):.3g}" for n in (4000, 1e6)] == ["4.43", "733"]
    assert [f"{1000 * 2 * (250e-6 + n * beta):.3g}" for n in (4000, 1e6)] == ["1.48", "244"]
    assert [f"{1000 * (6 * 250e-6 + 1.5 * n * beta):.3g}" for n in (4000, 1e6)] == ["2.23", "184"]
    beta = 102.2e-9
    assert [round(1000 * c) for c in (6 * (250e-6 + 1e6 * beta), 2 * (250e-6 + 1e6 * beta), 6 * 250e-6 + 1.5e6 * beta)] == [615, 205, 155]
    assert round(1e9 * (1 / 82e6 - 1 / 100e6), 1) == 2.2
    assert "4.43, 1.48 and 2.23\\,ms" in SOL and "733, 244 and 184\\,ms" in SOL and "615, 205 and 155\\,ms" in SOL


def test_exercise_8():
    assert "P = 1024, 1 MB: doubling 127.5 ms, ring 536.5 ms, halving 29.98 ms" in MODEL
    assert "gives 30.0\\,ms, against 127.5 for recursive doubling and 536.5 for the ring" in SOL


def test_problem():
    assert "n* at P = 4 = 160 kB" in MODEL and "= 160\\,000$ bytes" in SOL
    assert "by 8.55, approximation by 9.60" in MODEL and "grows by 8.55" in SOL and "grows by 9.60" in SOL
    assert "alpha/beta = 20,000 bytes on the laptop, 250,000 on the link" in MODEL
    assert "n* at P = 64 on the link = 7.44 MB" in MODEL and "n* at P = 1024 on the link = 63.61 MB" in MODEL
    assert "7.44\\,MB at $P = 64$ and 63.6\\,MB" in SOL
    assert "P = 64, 400 MB: star 2017 ms, doubling 96.06 ms, ring 32.76 ms" in MODEL
    assert "P = 1024, 400 MB: star 3.276e+04 ms, doubling 160.1 ms, ring 52.43 ms" in MODEL
    assert "32.8\\,ms against 96.1" in SOL and "52.4\\,ms against 160.1" in SOL
    assert "P = 1024, 8 bytes: star 20.46 ms, doubling 0.1 ms, ring 20.46 ms" in MODEL
    assert "by doubling 1.7 ms each, 170 ms in all; by halving 51.97 ms" in MODEL
    assert "bound 2 (P - 1) / P n beta at P = 1024 = 31.97 ms" in MODEL and "= 32.0$\\,ms, 16\\,\\%" in SOL
    assert round(1051.38 / 296.36, 2) == 3.55 and round(1174.03 / 294.60, 2) == 3.99
    assert round(26.27 - 22.79, 1) == 3.5


def test_interview_6():
    bandwidth = 2 * 511 / 512 * 1e9 / 25e9
    latency = 2 * 511 * 10e-6
    assert f"{1000 * bandwidth:.1f}" == "79.8" and f"{1000 * latency:.1f}" == "10.2"
    assert round(1000 * 9 * (10e-6 + 1e9 / 25e9)) == 360
