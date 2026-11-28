"""The numbers chapter 11's solutions quote, from the exercise scripts: computed or counted, so
exact on this machine (ex1 and ex8 draw random numbers with fixed seeds)."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/11-flashattention.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def test_rescales_and_shares():
    ex1 = run("ex1_rescales")
    assert "n 1000: 7.46 changes" in ex1 and "= 7.48), 2.06 in chunks" in ex1
    assert "n 100000: 12.14 changes" in ex1 and "= 12.09), 6.62" in ex1 and "6.62" in SOL
    ex2 = run("ex2_crossover")
    assert "d 64, T 64: T x T matrices 50.0%" in ex2 and "d 128, T 128: T x T matrices 50.0%" in ex2
    ex3 = run("ex3_memory")
    assert "T 32768: P 64.00 GiB" in ex3 and "T 131072: P 1024.00 GiB, L 16.00 MiB" in ex3


def test_footprint_and_orders():
    ex4 = run("ex4_footprint")
    for part in ("d 64, M 96 KiB: tiles 64 x 192, 45184 elements of 49152, 91.9% fits",
                 "d 64, M 48 KiB: tiles 64 x 96, 26752 elements of 24576, 108.9% DOES NOT FIT",
                 "d 128, M 192 KiB: tiles 128 x 192, 106752 elements of 98304, 108.6% DOES NOT"):
        assert part in ex4
    assert ex4.count("DOES NOT FIT") == 6
    ex5 = run("ex5_fa2_traffic")
    for part in ("Algorithm 1: 34.7 MiB, 3.7 times", "tiles of 64: 65.0 MiB, 2.0 times",
                 "tiles of 128: 33.0 MiB, 3.9 times", "tiles of 256: 17.0 MiB, 7.6 times"):
        assert part in ex5
    ex6 = run("ex6_causal_share")
    assert "visited 51.6%, masked 3.1%" in ex6 and "visited 56.2%, masked 12.5%" in ex6


def test_backward():
    ex7 = run("ex7_backward_flops")
    assert "backward 8.59, step 12.88" in ex7 and "backward 10.74, step 15.03" in ex7
    assert "25% of the backward, 16.7% of the step" in ex7
    ex8 = run("ex8_backward_float32")
    for part in ("T 64: flash backward in float32 7.8e-07, autograd in float32 4.8e-07",
                 "T 1024: flash backward in float32 5.8e-07, autograd in float32 6.1e-07"):
        assert part in ex8


def test_problem():
    pb = run("pb_traffic_budget")
    for part in ("d 64, M 96 KiB: rule 64x192 ratio 3.7 (fits), count / (T^2 d^2 / M) = 13.01;"
                 " Alg. 1 best 16x256 ratio 5.1; FA-2 best 256x16 ratio 7.6",
                 "d 128, M 48 KiB: rule 48x48 ratio 0.5 (does not fit), count / (T^2 d^2 / M)"
                 " = 12.31; Alg. 1 best 16x64 ratio 0.7; FA-2 best 64x16 ratio 1.0",
                 "Alg. 1 best 16x32 ratio 0.3; FA-2 best 32x16 ratio 0.5",
                 "served by a cache, d 64: ratio 64.7"):
        assert part in pb
    assert "between 12.31 and 13.38" in SOL.lower() and "64.7" in SOL
