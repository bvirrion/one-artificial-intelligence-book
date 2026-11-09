"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/12-clipping-accumulation-and-batch-size.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def effective(w):
    return sum(w) ** 2 / sum(x * x for x in w)


def test_bloom_and_weighting_arithmetic():
    assert 2048 // (2 * 8) == 128 and 16 // (2 * 8) == 1 and 192 // 8 == 24
    per = 9_765_625 // 127
    assert per == 76_894 and per // 16 == 4_805 and per // 32 == 2_402
    sizes = [3000, 1000, 2500, 1500]
    assert [4 * n for n in sizes] == [12_000, 4_000, 10_000, 6_000] and sum(sizes) == 8000
    assert "$1/12\\,000$, $1/4\\,000$, $1/10\\,000$ and $1/6\\,000$" in SOL


def test_partial_cycle_and_effective_micro_batches():
    cycles = 10e6 / 4_194_304
    assert round(cycles, 2) == 2.38 and round((cycles - 2) * 4.194304, 1) == 1.6 and round(cycles - 2, 2) == 0.38
    assert round((cycles - 2) * 4_194_304 / 10e6, 2) == 0.16 and 5 / 8 == 0.625
    w25 = [0.19, 0.19, 0.19, 0.25, 0.32, 0.43, 0.57, 0.78]
    w10 = [0.00, 0.01, 0.01, 0.02, 0.05, 0.11, 0.23, 0.50]
    w05 = [0.00, 0.00, 0.00, 0.00, 0.01, 0.02, 0.08, 0.29]
    assert round(sum(w25), 2) == 2.92 and round(sum(x * x for x in w25), 2) == 1.39 and round(effective(w25), 1) == 6.1
    assert round(sum(w10), 2) == 0.93 and round(sum(x * x for x in w10), 3) == 0.318 and round(effective(w10), 1) == 2.7
    assert round(effective(w05), 1) == 1.8
    assert round(0.229 * 8, 2) == 1.83


def test_batch_size_rules_and_the_budget():
    assert math.isclose(8e-3 * math.sqrt(4 / 16), 4e-3) and math.isclose(8e-3 * math.sqrt(64 / 16), 1.6e-2)
    assert round(3.6344 - 3.5955, 3) == 0.039 and round(4.5255 - 3.8530, 2) == 0.67
    assert round(34 / 21, 2) == 1.62 and round(160_000 * 64 / 1e6 * 20 / 60, 1) == 3.4 and 4 * 2 * 3 == 24
    out = run("batch_sheet.py")
    for row in ("accumulation steps 4, effective batch 512 sequences = 1,048,576 tokens",
                "3.64 s per update, 95,367 updates, 4.0 days", "pre-clip norm 1.24", "pre-clip norm 4.96"):
        assert row in out, row
    assert round(95_367 * 1_048_576 / (32 * 9000)) == 347_221 and "$95\\,367 \\times 3.64 = 347\\,000$" in SOL


@pytest.mark.reference
def test_exercise_runs():
    out = run("equivalence.py")
    for row in ("SGD: x8 gradients | x8 rate      largest weight difference 0.00e+00, largest weight change 5.17e-01",
                "AdamW: x8 gradients | eps / 8    largest weight difference 0.00e+00, largest weight change 1.49e-01",
                "AdamW: x8 gradients | same eps   largest weight difference 7.71e-02"):
        assert row in out, row
    out = run("loop_check.py")
    for row in ("correct      passes  norm ratio to the one-batch gradient 1.000",
                "no_division  FAILS   norm ratio to the one-batch gradient 8.000",
                "zero_inside  FAILS   norm ratio to the one-batch gradient 0.229"):
        assert row in out, row
    out = run("partial.py")
    for row in ("physics              6,088           8    0.13 %", "biology              7,744           0    0.00 %",
                "divided by 8    norm ratio to the true mean 0.6250", "lab's weights   norm ratio to the true mean 1.0000"):
        assert row in out, row
    out = run("where_cosine.py")
    for row in ("norm of the mean gradient 0.650",
                "clip 0.25: cosine 0.935; weight of micro-batches 1 to 8 0.19 0.19 0.19 0.25 0.32 0.43 0.57 0.78",
                "clip 0.10: cosine 0.714; weight of micro-batches 1 to 8 0.00 0.01 0.01 0.02 0.05 0.11 0.23 0.50",
                "clip 0.05: cosine 0.580; weight of micro-batches 1 to 8 0.00 0.00 0.00 0.00 0.01 0.02 0.08 0.29"):
        assert row in out, row
