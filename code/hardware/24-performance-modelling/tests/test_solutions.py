"""The exact numbers chapter 24's solutions quote, rerun where they are a model: ex1, ex3, ex5,
ex6, ex7, ex8 and the weekend problem. ex4 is measured on the laptop and not rerun here; ex2
is by hand and checked as arithmetic."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/24-performance-modelling.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
SOL = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_calls_ring_tree_and_buckets():
    ex1 = run("ex1_calls")
    assert "TINY B 8 T 16: 48 calls, step 2.04 ms, calls 1.83 ms = 89.8%" in ex1
    assert "= 23.3%" in ex1 and "= 8.6%" in ex1
    assert "89.8\\,\\% of TINY's predicted step (48 calls, 1.83 of 2.04~ms), 23.3\\,\\% of SMALL's and 8.6" in SOL
    ex3 = run("ex3_ring_tree")
    assert "the ring wins from 11,765 bytes" in ex3 and "1,000,000 bytes: ring 14.700 ms, tree 48.300 ms" in ex3
    assert "From 11,765 bytes the ring wins, and at 1~MB it is 14.7~ms against 48.3~ms" in SOL
    ex5 = run("ex5_buckets")
    assert "0 MB 91.3," in ex5 and "4 MB 122.5" in ex5 and "best 0 MB" in ex5
    assert "0 MB 123.5," in ex5 and "1 MB 112.6," in ex5 and ex5.endswith("best 1 MB")
    assert "a bucket per block, 91.3~ms" in SOL and "to 122.5~ms at 4~MB" in SOL
    assert "a bucket per block costs 123.5~ms and the best is 1~MB, 112.6~ms" in SOL


def test_by_hand_bubble():
    assert min(m for m in range(1, 100) if 3 / (m + 3) <= 0.1) == 27
    assert min(m for m in range(1, 100) if 3 / m <= 0.1) == 30
    assert f"{3 / 19:.1%}" == "15.8%" and f"{3 / 16:.1%}" == "18.8%"
    assert "gives $M \\geq 27$" in SOL and "gives $M \\geq 30$" in SOL and "15.8\\,\\%" in SOL


def test_megatron_spread_and_crossover():
    ex6 = run("ex6_megatron")
    for P in ("3.6", "7.5", "39.1", "76.1", "310.1", "529.6"):
        assert f"{P}B: eq.(2) {P};" in ex6
    assert "3.7 s an iteration" in ex6 and "54.1 s an iteration" in ex6 and "44% vs 44.2%" in ex6
    assert "46% vs 45.5%" in ex6 and "from 3.7 to 54.1" in SOL
    ex7 = run("ex7_spread")
    assert ("spread 0.5: peak FLOP/s 71.0, link rate 53.9, overlap 26.7, memory bandwidth 11.7, "
            "cost per call 5.9 ms") in ex7
    assert "share of peak 71.0~ms of swing, link rate 53.9, overlap 26.7, memory bandwidth 11.7, cost per call 5.9" in SOL
    ex8 = run("ex8_crossover")
    assert "context 2048: A is faster at no batch up to 4096" in ex8
    assert "context 512: A is faster at no batch up to 4096" in ex8
    assert "context 128: A is faster from batch 75" in ex8 and "context 32: A is faster from batch 66" in ex8
    assert "at 128 tokens, from a batch of 75; at 32, from 66" in SOL


def test_two_parts():
    pb = run("pb_two_parts")
    assert "A100 4967.42 ms, TPU v4 5714.39 ms, TPU/A100 1.15; compute-bound share on the A100 90%" in pb
    assert "A100 9.34 ms, TPU v4 12.10 ms, TPU/A100 1.30" in pb and "A100 52.84 ms, TPU v4 68.47 ms" in pb
    assert "training, 8 x 2048 tokens TPU/A100 from 0.81 to 1.65" in pb
    assert "decode, batch 64 TPU/A100 from 1.30 to 1.30" in pb
    for quote in ("The A100 takes 4,967.42~ms and TPU~v4 5,714.39~ms: TPU/A100 1.15", "(7) 90\\,\\%",
                  "Batch 1: 9.34 and 12.10~ms; batch 64: 52.84 and 68.47~ms", "(9) From 0.81 to 1.65",
                  "anywhere from 0.81 to 1.65 times"):
        assert quote in SOL
    kv = 2 * 2 * 32 * 2048 * 4096
    assert f"{kv / 1e9:.2f}" == "1.07" and f"{64 * kv / 1e9:.1f}" == "68.7"
    assert int((40e9 - 13.42e9) / kv) == 24 and int((32 * 2**30 - 13.42e9) / kv) == 19
