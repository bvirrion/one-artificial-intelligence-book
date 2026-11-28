"""The exact numbers chapter 20's solutions quote, rerun: dead nodes, shapes, stored against
recomputed, names, the reduced graph, CSE. The timing exercises (ex4, ex6 and the problem)
are measured on the laptop and not rerun here."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/20-project-a-tiny-tensor-compiler.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_graph_passes():
    ex1 = run("ex1_dead_code")
    assert "500 graphs: 2674 of 5246 nodes are dead" in ex1
    assert "kernels: 1851 before, 629 after" in ex1 and "239,944 before, 76,992 after" in ex1
    assert "2,674 are dead" in SOL and "1,851 to 629" in SOL
    ex2 = run("ex2_shapes")
    assert "(3, 5) + (3,) rejected: cannot broadcast (3, 5) with (3,)" in ex2
    assert "sum((3, 5)) * (3, 1) -> [3, 3]" in ex2
    ex3 = run("ex3_shared")
    assert "stored kernels 2, allocated 16 MB, moved 32 MB, exp per element 1" in ex3
    assert "recomputed kernels 1, allocated 8 MB, moved 16 MB, exp per element 2" in ex3


@needs_gxx
def test_names_reduction_cse():
    ex5 = run("ex5_names")
    prefix, sanitised = ex5.split("sanitised:")
    assert prefix.count("compiles") == 4 and "'x.0' kernels.cpp" in prefix
    assert sanitised.count("compiles") == 6
    ex7 = run("ex7_reduce")
    assert "failing graph: 6 operations reduced: 2 operations" in ex7
    assert "t5 = mul(x0, x2) [5, 4] t9 = add(x0, t5) [5, 4]" in ex7
    ex8 = run("ex8_cse")
    assert "built twice 9 nodes, kernels 1, moved 16 MB" in ex8
    assert "after CSE 6 nodes, kernels 2, moved 32 MB" in ex8
    assert "100 random graphs: 1052 nodes, 1003 after CSE" in ex8 and "0 of 100 disagree" in ex8
    assert "49 of 1,052 nodes" in SOL
