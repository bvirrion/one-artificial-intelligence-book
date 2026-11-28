"""The exact numbers chapter 23's solutions quote, rerun where they are counted: the embedding
table, the NUMA arithmetic and the weekend problem (from captured outputs). ex3, ex5, ex6 and
ex7 are measured on the laptop and not rerun here; ex8 reads the machine; ex2 is by hand."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/23-linux-for-accelerators.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
SOL = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_embedding_and_numa():
    ex1 = run("ex1_embedding")
    assert "table 393 MiB" in ex1
    assert "4 KiB pages: 100,514 in the table, 15,138 touched by the batch, 7.39 times the TLB" in ex1
    assert "2 MiB pages: 197 in the table, 197 touched by the batch, 0.10 times the TLB" in ex1
    ex4 = run("ex4_numa")
    for row in ("50% remote: 109.0 ns, 1.36", "100% remote: 138.0 ns, 1.73", "50% remote: 164.0 ns, 1.49",
                "100% remote: 218.0 ns, 1.98"):
        assert row in ex4, row
    for quoted in ("393~MiB", "100,514", "15,138", "7.39 times", "109~ns", "1.36 and 1.73", "1.49 and 1.98"):
        assert quoted in SOL, quoted


def test_weekend_problem():
    pb = run("pb_node")
    assert "14.00 -> 8.97 ns, 1.55 times [1.47, 1.92]" in pb
    assert "pinned over free: 1.00 on a quiet machine, 1.82 pinned onto a busy CPU" in pb
    assert "local: 400 ms" in pb and "remote: 690 ms" in pb and "costs 290 ms a step, 1.72 times" in pb
    for quoted in ("1.55 times faster, [1.47, 1.92]", "(7) 1.00", "(8) 1.82", "400~ms local, 690~ms remote",
                   "290~ms a step, 1.72 times"):
        assert quoted in SOL, quoted
