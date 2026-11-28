"""The numbers chapter 13's solutions quote. The counted and exact exercises are checked to the
digit; the measured ones are `reference` tests of this machine, checked by orderings and bands."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/13-quantised-and-sparse-operations.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout


def nums(line):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", line.replace(",", ""))]


def test_counted_and_exact():
    ex1 = run("ex1_roof_batch").splitlines()
    assert [line.split()[-1] for line in ex1] == ["16", "4", "2"]
    assert "from $B = 16$; int8 from $B = 4$; int4 from $B = 2$" in SOL
    ex2 = run("ex2_accumulator_bits")
    for phrase in ("K = 4,096: worst sum 67,108,864, needs 28 bits", "at most 131,071",
                   "at most 33,554,431", "int8 into int16: at most 1 ", "at most 511"):
        assert phrase in " ".join(ex2.split()), phrase
    ex3 = [nums(line)[-1] for line in run("ex3_saturation").splitlines()]
    assert ex3 == [0.0, 0.0, 0.0, 0.5242, 3.489] and "0.52\\,\\% saturate up to 191" in SOL
    ex4 = run("ex4_signed")
    assert "-2,114,037 to 2,120,387" in ex4 and "1000 of 1000 rows" in " ".join(ex4.split())
    ex5 = {int(nums(line)[0]): [float(x) for x in re.findall(r"error ([\d.]+)", line)]
           for line in run("ex5_block_size").splitlines()}
    assert ex5[64][0] == 0.138 and ex5[32][1] == 0.165
    ratios = [p2 / s16 for s16, p2 in ex5.values()]
    assert 1.36 < min(ratios) and max(ratios) < 1.55 and "37 to 54\\,\\%" in SOL
    ex7 = run("ex7_nm_patterns")
    assert "2:4 minimum : 2.58 bits a group, 17.29 MiB, 1.85" in " ".join(ex7.split())
    assert "18.00 MiB, 1.78" in ex7


def test_crossover():                                   # reads the captured s09, so exact
    lines = run("ex6_crossover").splitlines()
    per = [nums(line)[-1] for line in lines[:-1]]
    assert per == [0.49, 0.52, 0.50, 0.50, 0.42] and "0.49 to 0.52~ns" in SOL
    assert "equal at sparsity 57.1%" in lines[-1] and "equal at 57.1\\,\\%" in SOL
    assert "7.17 ms on average" in lines[-1]


def best_rows(text):
    return {int(nums(line)[0]): [float(x) for x in re.findall(r"x([\d.]+)", line)]
            for line in text.splitlines() if line.startswith("B ")}


@pytest.mark.reference
def test_measured():
    ex8 = best_rows(run("ex8_in_cache"))
    assert all(r[1] > r[0] > 3 for r in ex8.values())          # int4 > int8 > float32
    assert all(r[1] / r[0] < 1.5 for b, r in ex8.items() if b >= 16)
    assert ex8[1][1] / ex8[1][0] > 1.2                          # int4's edge is largest at B = 1
    assert "6.41 and int4 9.96 times faster" in SOL and "1.14 to 1.19 times" in SOL


@pytest.mark.reference
def test_problem():
    out = run("pb_bytes_bits")
    pb = best_rows(out)
    assert 3.4 < pb[1][0] < 6.0 and 6.8 < pb[1][1] < 11.0       # about the bytes ratios
    assert all(min(r) > 3 for r in pb.values())                 # never below 1.2
    assert "below x1.2 from B = None" in out
    assert pb[1][1] / pb[1][0] > 1.4 > pb[64][1] / pb[64][0] > 1.0
    assert "4.80 and 8.10 at $B = 1$" in SOL and "Neither falls below 1.2" in SOL
