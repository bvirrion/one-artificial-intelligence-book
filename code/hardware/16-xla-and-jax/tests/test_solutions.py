"""The numbers chapter 16's solutions quote. All are exact (programs, counts, bytes) except
ex8's times, a `reference` test of this machine checked by ordering."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/16-xla-and-jax.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def one_core():
    """XLA's CPU backend splits loops into parallel calls when it sees several cores: the
    exercises were run, like the captures, on one."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True,
                         env=dict(os.environ, JAX_PLATFORMS="cpu"), preexec_fn=one_core).stdout
    return " ".join(out.split())


def test_programs():
    ex1 = run("ex1_grad_jaxpr")
    assert "forward : 9 primitives, 1 fusion, 12.01 MiB" in ex1
    assert "gradient: 24 primitives, 1 fusion, 8.00 MiB" in ex1 and "mul 13" in ex1
    assert "13 \\texttt{mul} against 4" in SOL and "12.01~MiB and its gradient 8.00~MiB" in SOL
    ex2 = run("ex2_predict_fusions")
    assert "scaled_sum : 1 fusion; entry runs fusion, reduce-window, reduce" in ex2
    assert "sum_and_max: 2 fusion; entry runs fusion, reduce-window, reduce-window, fusion" in ex2
    assert "normalise : 1 fusion; entry runs reduce-window, reduce, fusion" in ex2
    ex3 = run("ex3_matmul_cost")
    for n, i in ((128, "21.3"), (512, "85.3"), (2048, "341.3")):
        assert f"n {n}:" in ex3 and f"intensity {i} flop/B" in ex3 and i in SOL
    ex6 = run("ex6_loops")
    assert "unrolled: 300 jaxpr equations, 0 while loop, 100 sine" in ex6
    assert "rolled : 1 jaxpr equations, 1 while loop, 1 sine" in ex6
    assert "same values: True" in ex6


def test_memory_and_buckets():
    ex4 = run("ex4_donate_params")
    for phrase in ("parameters: 3.00 MiB in 4 arrays",
                   "kept : aliased 0.00 MiB, arguments + outputs - aliased 6.20 MiB, temporaries 0.56",
                   "donated: aliased 3.00 MiB, arguments + outputs - aliased 3.19 MiB, temporaries 2.26"):
        assert phrase in ex4, phrase
    assert "6.76~MiB in all" in SOL and "5.45~MiB, a saving of 1.31~MiB" in SOL
    ex5 = run("ex5_buckets")
    assert "20 lengths, 5 programs, for sizes [128, 256, 512, 1024, 2048]" in ex5
    sizes = sum(1 << (n - 1).bit_length() for n in range(100, 2_100, 100))
    assert sizes == 27_520 and "27,520 against 21,000" in SOL
    ex7 = run("ex7_passes")
    assert "19 snapshots" in ex7 and ex7.index("tree_reduction_rewriter") < ex7.index("fusion (")
    assert ex7.count("copies") == 3


def test_problem():
    pb = run("pb_fused")
    assert "jaxpr: 16 primitives" in pb
    assert "entry runs: reduce-window, reduce, fusion, reduce-window, fusion, fusion" in pb
    assert "bytes accessed 24.53 MiB; one pass would move 8.01 MiB" in pb
    assert "24.53~MiB against 8.01~MiB, 3.06 times" in SOL


@pytest.mark.reference
def test_compile_time_measured():
    rows = re.findall(r"(\d+) operations: compile +([\d.]+) ms", run("ex8_compile_time"))
    times = [float(t) for _, t in rows]
    assert [int(n) for n, _ in rows] == [8, 32, 128, 512] and times[-1] > times[0]
