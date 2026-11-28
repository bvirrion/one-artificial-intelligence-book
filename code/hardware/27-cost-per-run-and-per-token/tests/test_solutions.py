"""The exact numbers chapter 27's solutions quote, rerun: every exercise script and the weekend
problem, and the by-hand exercises as arithmetic. Published and assumed inputs; a model."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/27-cost-per-run-and-per-token.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_by_hand():
    hours = 6 * 70e9 * 15e12 / (0.4 * 989.5e12) / 3600
    assert f"{hours / 1e6:.2f}" == "4.42" and f"{hours * 4.59 / 1e6:.1f}" == "20.3"
    assert "4.42 million GPU-hours, which rent for \\$20.3 million" in SOL
    assert f"{4.59 * 2.2:.0f}" == "10" and "above about \\$10" in SOL


def test_life_and_mfu_gap():
    ex3 = run("ex3_life")
    assert "3 yr $ 1.84 $ 2.27 $ 3.56" in ex3 and "6 yr $ 0.99 $ 1.20 $ 1.84" in ex3
    assert "5 yr $ 1.16 $ 1.42 $ 2.19" in ex3 and "at 23.0% of hours used" in ex3
    assert "from \\$1.84 to \\$0.99" in SOL and "\\$2.27 to \\$1.20" in SOL and "23.0\\,\\%" in SOL
    ex4 = run("ex4_mfu_gap")
    assert "0.38: the A100 needs 0.84" in ex4 and "0.41: the A100 needs 0.90" in ex4
    assert "0.43: the A100 needs 0.95" in ex4 and "0.84, 0.90 and 0.95" in SOL


def test_context_batch_int8_fleet():
    ex5 = run("ex5_context")
    for c, cost, share in ((128, "0.346", "8%"), (512, "0.422", "24%"), (2048, "0.729", "56%"),
                           (4096, "1.138", "72%")):
        assert f"context {c}: ${cost} per million, cache {share}" in ex5
    assert "8\\,\\% of each step at 128" in SOL and "from \\$0.346 to \\$1.138" in SOL
    ex6 = run("ex6_batch_fit")
    for c, b, cost in ((512, 247, "0.137"), (2048, 61, "0.493"), (8192, 15, "1.976"), (32768, 3, "8.246")):
        assert f"context {c}: batch up to {b}, ${cost}" in ex6
    assert "247 at 512 tokens of context, 61 at 2,048, 15 at 8,192 and 3 at 32,768" in SOL
    ex7 = run("ex7_int8")
    assert "bf16 weights: batch 1 $5.532, batch 16 $0.729; batch up to 61" in ex7
    assert "int8 weights: batch 1 $2.977, batch 16 $0.569; batch up to 68" in ex7
    assert "from \\$5.532 to \\$2.977" in SOL and "from \\$0.729 to \\$0.569" in SOL
    ex8 = run("ex8_fleet")
    assert "batch 1: 19.91M tokens a GPU a day; 51 GPUs, $5,618 a day" in ex8
    assert "batch 16: 151.14M tokens a GPU a day; 7 GPUs, $771 a day" in ex8
    assert "51 GPUs at \\$5,618 a day" in SOL and "7 GPUs and \\$771 a day" in SOL
    assert round(86400 / 19.91e6 * 1e3, 1) == 4.3 and round(16 / 151.14e6 * 86400 * 1e3, 1) == 9.1


def test_cheapest_token():
    pb = run("pb_cheapest_token")
    for b, h, a, tie in ((1, "5.149", "5.874", "2.80"), (16, "0.346", "0.394", "2.80"),
                         (64, "0.106", "0.120", "2.80"), (128, "0.066", "0.106", "1.98"),
                         (512, "0.060", "0.105", "1.82")):
        assert re.search(rf"batch +{b}: H100 {h} A100 {a} .* tie at \${tie}", pb), b
    assert "cheaper up to batch 64; the H100 from batch 128" in pb
    assert "\\$2.80 from batch 1 to 64, \\$1.98 at 128, \\$1.82 at 256 and 512" in SOL
    assert "the A100 is cheaper up to batch 64, the H100 from batch 128" in SOL
