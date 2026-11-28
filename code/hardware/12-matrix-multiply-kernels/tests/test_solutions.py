"""The numbers chapter 12's solutions quote. The counted exercises are exact; the measured ones
are `reference` tests of this machine, checked by orderings and bands."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/12-matrix-multiply-kernels.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout


def nums(line):
    return [float(x) for x in re.findall(r"\d+\.?\d*", line.replace(",", ""))]


def test_counted():
    ex1 = run("ex1_strides").splitlines()
    assert [nums(line)[-1] for line in ex1] == [1.062, 0.125, 1.062, 2.0, 0.125, 2.0]
    assert "0.125 L1 misses per multiply-add for \\texttt{ikj}" in SOL
    ex2 = run("ex2_working_set")
    assert "largest square tile for L2: 418" in ex2 and "64 for L1, 418 for L2 and 1,448" in SOL
    ex3 = run("ex3_registers").splitlines()
    assert ex3[0].split(":")[0].strip() == "4 x 24" and "1.71 per load" in ex3[0]
    assert ex3[1].startswith(" 6 x 16") and "26 shapes fit" in ex3[-1] and "26 shapes fit" in SOL
    ex4 = run("ex4_covered")
    assert "right for 22 sizes" in ex4 and "all multiples of 48: True (22 exist)" in ex4
    assert "98.8032%" in ex4 and "99.6094%" in ex4 and "98.8\\,\\% of $C$ at 1,000" in SOL
    ex5 = [nums(line)[2] for line in run("ex5_packing_counted").splitlines()]
    assert ex5 == [483, 352, 1138, 352, 1138, 352]
    assert "483 times at $n = 1{,}000$ and 1,138 at 1,024" in SOL


def test_rounding():
    rows = [[x for i, x in enumerate(nums(line)) if i not in (0, 2)]
            for line in run("ex7_rounding").splitlines()]      # drop n and "blocks of 256"
    assert rows[0] == [5.64, 5.64, 4.55] and rows[3][:2] == [47.85, 12.98]
    assert rows[2][1] == 11.49 and "11.49 at 1,024 and 12.98 at 2,048" in SOL
    assert all(r[1] < r[0] for r in rows[2:])


@pytest.mark.reference
def test_measured():
    ex6 = {tuple(nums(line)[:2]) + (("no unroll" in line),): nums(line)[-1]
           for line in run("ex6_kc_sweep").splitlines()}
    best = ex6[(256, 120, False)]
    assert ex6[(32, 120, False)] < 0.85 * best            # the other sizes move with the load
    assert ex6[(256, 120, True)] < 0.65 * best
    ex8 = [nums(line) for line in run("ex8_skinny").splitlines()[1:]]
    rates = [r[2] for r in ex8]
    assert rates == sorted(rates) and rates[0] < 0.2 * 151.1 and rates[-1] > 0.6 * 151.1
    assert "bound by memory below $m \\approx 13$" in SOL


@pytest.mark.reference
def test_problem():
    lines = run("pb_peak").splitlines()
    summary = [line for line in lines if "best kernel" in line]
    for line in summary:
        ours, blas, gap = nums(line)[1:4]
        assert 0.4 < ours / 100 < 0.95 and ours < blas and 1.0 < gap < 1.5
    assert "From 0.5" in SOL or "from 0.5\\,\\% to 66.8\\,\\%" in SOL
