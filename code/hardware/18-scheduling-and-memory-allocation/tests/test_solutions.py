"""The numbers chapter 18's solutions quote, all exact: counts on graphs, on the simulated
allocator, and gradients compared bit for bit."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/18-scheduling-and-memory-allocation.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_orders():
    ex1 = run("ex1_batch")
    for b, p in ((16, 144), (64, 576), (256, 2304)):
        assert f"batch {b}: peak {p} KiB while gelu runs, 9 KiB per example" in ex1
    ex2 = run("ex2_all_orders")
    assert "20 valid orders peak KiB: number of orders: 576: 4, 768: 16" in ex2
    assert "2400 valid orders peak KiB: number of orders: 640: 44, 832: 856, 1024: 1500" in ex2
    ex3 = run("ex3_greedy_miss")
    assert "greedy: t0 t5 t4 t6 t1 t2 t3 t7; live KiB 2 3 5 7 11 15 21 18" in ex3
    assert "best : t0 t1 t3 t4 t5 t7 t2 t6; live KiB 2 6 14 12 13 14 10 12" in ex3


def test_recomputation():
    ex4 = run("ex4_every_k")
    assert "k 2: 8 segments, peak 22S" in ex4 and "k 4: 4 segments, peak 28S" in ex4
    assert "k 16: 1 segments, peak 85S" in ex4 and "lowest peak: k = 2, 22S" in ex4
    ex5 = run("ex5_no_dropout")
    assert ex5.count("gradient equal True, next random number equal True") == 3
    assert "dropout 0.1: preserve_rng_state=False: gradient equal False, next random number equal False" in ex5
    ex6 = run("ex6_selective_length")
    for T, share, cost in ((128, 18.2, 2.2), (512, 47.1, 7.5), (1024, 64.0, 12.9), (4096, 87.7, 29.2)):
        assert f"T {T}: scores and softmax {share} % of the bytes; recompute {cost} %" in ex6
    pb = run("pb_fit_step")
    for phrase in ("step needs 234.64 MiB: parameters 3.60, gradients 3.60",
                   "AdamW 7.19, activations 220.25 (a block 52.00); budget 199.44, 35.20 over",
                   "every block : saves 148.00 MiB, fits True, recomputes 7602.2 MFLOP, 31.05 %",
                   "2 whole blocks : saves 48.00 MiB, fits True, recomputes 3801.1 MFLOP, 15.53 %",
                   "9 tensors : saves 36.00 MiB, fits True, recomputes 9.4 MFLOP, 0.04 %",
                   "recomputed tensors: GELU, residual 1, residual 2"):
        assert phrase in pb, phrase
    assert "7,593~MFLOP fewer" in SOL and round(7602.2 - 9.4) == 7593


def test_memory():
    ex7 = run("ex7_arena_graphs")
    assert "birth order: arena = peak in 56 of 200 graphs, worst arena/peak 1.75" in ex7
    assert "largest first : arena = peak in 184 of 200 graphs, worst arena/peak 1.19" in ex7
    ex8 = run("ex8_length_order")
    assert "random : 13 reservations, reserved 168.00 MiB for at most 143.86 MiB" in ex8
    assert "increasing: 19 reservations, reserved 246.00 MiB" in ex8
    assert "decreasing: 13 reservations, reserved 168.00 MiB" in ex8
    own = ex8.split("own-size segments")[1]
    assert "random : 16 reservations, reserved 152.00 MiB" in own
    assert "increasing: 68 reservations, reserved 584.00 MiB" in own
