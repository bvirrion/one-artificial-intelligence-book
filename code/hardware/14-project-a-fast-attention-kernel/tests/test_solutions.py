"""The numbers chapter 14's solutions quote. Everything here is exact or counted: interpreted
kernels, the interpreter's counts, closed forms and resources compiled for sm_80; nothing is
timed. The interpreted exercises need TRITON_INTERPRET=1, which capture and test_code set."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/14-project-a-fast-attention-kernel.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
interpreted = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1",
                                 reason="the kernels run under Triton's interpreter")


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def test_counted_and_closed_forms():
    ex1 = run("ex1_tiles_visited")
    for phrase in ("T 128: 16 pairs, 10 visited (62.5%), 4 on the diagonal need the mask (40.0%",
                   "T 4096: 16384 pairs, 8256 visited (50.4%), 128 on the diagonal need the mask"
                   " (1.6%", "tiles 64, T 128: 4 pairs, 3 visited (75.0%)"):
        assert phrase in ex1, phrase
    ex4 = run("ex4_closed_form")
    assert "kernel 70,254,592 (model 70,254,592), lab.gpt 545,259,520 (counted 545,259,520)" in ex4
    assert "ratio 7.76" in ex4 and "= 8.00" in ex4
    ex7 = run("ex7_decode")
    for phrase in ("4 programs, 1 row of 32 real (3.1%); K and V 1.00 MiB",
                   "K and V 64.00 MiB", "8.25 KiB (0.806%", "33.00 KiB (0.050%"):
        assert phrase in ex7, phrase
    for phrase in ("70,254,592 bytes", "545,259,520", "8.25~KiB for 8 chunks", "0.050\\,\\%"):
        assert phrase in SOL, phrase


def test_compiled():
    ex6 = run("ex6_tile_sweep")
    stack = {(int(m), int(n)): int(s) for m, n, s in
             re.findall(r"tiles +(\d+) x +(\d+): +\d+ registers, +(\d+) B stack", ex6)}
    assert sorted(t for t, s in stack.items() if s == 0) == [
        (32, 32), (32, 64), (64, 32), (64, 64), (128, 32), (128, 64)]
    assert min(s for (_, n), s in stack.items() if n >= 128) == 216
    assert max(stack.values()) == 14192 and stack[256, 32] == 8
    shared = [(int(m), int(n), float(k)) for m, n, k in
              re.findall(r"tiles +(\d+) x +(\d+): .*? B stack, +([\d.]+) KiB", ex6)]
    assert all(4 * 32 * (m + 2 * n) / 1024 == k for m, n, k in shared)     # the fit, 2 stages
    pb = run("pb_report")
    assert "chosen: 128 x 64" in pb
    assert re.findall(r"128 x 64 ratio +([\d.]+)", pb) == ["9.1", "13.7", "19.0", "23.8", "27.4"]
    assert re.findall(r"32 x 32 ratio +([\d.]+)", pb) == ["5.2", "6.2", "7.0", "7.5", "7.8"]
    assert "tiles 128 x 64: 255 registers, 0 B stack, 32.0 KiB shared, usable" in pb
    for phrase in ("9.1, 13.7, 19.0, 23.8 and 27.4", "from 696 to 7,672 bytes",
                   "from 216 to 14,192 bytes", "96.0~KiB"):
        assert phrase in SOL, phrase


@interpreted
def test_interpreted():
    ex3 = run("ex3_padding")
    for phrase in ("row mask <= T , outputs only: 0 of 140", "row mask <= T , zero padding: 132",
                   "no load mask on V , outputs only: 132", "no load mask on V , zero padding: 0"):
        assert phrase in ex3, phrase
    ex8 = run("ex8_tolerance")
    assert "correct kernel : shapes over 1e-5, 1e-3, 1e-2, 1e-1: [0, 0, 0, 0]" in ex8
    assert "float16 accumulator : shapes over 1e-5, 1e-3, 1e-2, 1e-1: [140, 1, 0, 0]" in ex8
    assert "row mask <= T : shapes over 1e-5, 1e-3, 1e-2, 1e-1: [0, 0, 0, 0]" in ex8
    ex5 = run("ex5_saved")
    assert "T 128: lab.gpt keeps 0.27 MiB, the kernel 0.064 MiB" in ex5
    assert "T 1024: lab.gpt keeps 17.00 MiB, the kernel 0.516 MiB besides Q, K and V; ratio 33.0" in ex5


def test_model_exercise():
    ex2 = run("ex2_scale")
    for phrase in ("random , scale 1/sqrt(d): entropy 3.473", "random , scale 1/d : entropy 3.894",
                   "BASE layer 1, scale 1/sqrt(d): entropy 1.868 nats, largest weight 0.442",
                   "BASE layer 1, scale 1/d : entropy 3.646 nats, largest weight 0.077"):
        assert phrase in ex2, phrase


def test_bfloat16_ratio():
    h, d, T, n = 4, 32, 2048, 64
    assert round((h * (16 * T * T + 8 * T * d) + T * T) / (2 * h * d * T * (n + 3)), 2) == 7.82
    assert round(545_259_520 / (4 * h * d * T * (T // 64 + 3)), 2) == 14.86
    assert "7.82 instead of 7.76" in SOL and "= 14.86$" in SOL
