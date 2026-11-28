"""The numbers chapter 5's solutions quote. Counted and published-arithmetic exercises are checked
exactly; measured ones are rerun and checked only for the orderings the solutions rely on."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/05-memory-bandwidth-and-arithmetic-intensity.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(*cmd):
    return subprocess.run(list(cmd), cwd=HERE, capture_output=True, text=True, check=True).stdout


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", line)]


def test_counted():
    ex2 = run(sys.executable, "exercises/ex2_matmul_intensity.py")
    assert "A100 FP16 tensor: compute-bound from M = 330" in ex2 and "M =  4096:  227.56" in ex2
    assert "from $M = 13$ on the laptop" in SOL and "330 on its tensor cores" in SOL
    ex3 = run(sys.executable, "exercises/ex3_decode_batch.py")
    assert "batch 214" in ex3 and "batch 247" in ex3 and "batch 13" in ex3 and "batch 26" in ex3
    ex7 = run(sys.executable, "exercises/ex7_published_mfu.py")
    assert "29.8%" in ex7 and "45.7%" in ex7 and "  976 TFLOP/s" in ex7
    ex8 = run(sys.executable, "exercises/ex8_kv_decode.py")
    assert "L =  8,192, B =  64:     3.8 FLOP/byte" in ex8 and "KV 99.7% of the bytes" in ex8
    pb = run(sys.executable, "exercises/pb_roofline.py")
    assert "largest error from DRAM: LayerNorm, 5.06 times" in pb and "5.06 times" in SOL


def test_measured_orderings():
    ex4 = {line.split()[0]: nums(line)[-1] for line in
           run(sys.executable, "exercises/ex4_in_cache.py").splitlines()[1:]}
    assert ex4["triad"] > 2.5 and ex4["LayerNorm"] > 2.5 and ex4["GELU"] < 1.6 and ex4["softmax"] < 1.6
    ex5 = run(sys.executable, "exercises/ex5_hidden_copy.py")
    assert "aten::copy_                9 calls" in ex5 and "aten::empty                9 calls" in ex5
    fill = nums(ex5.splitlines()[-1])
    assert fill[1] > 1.5 * fill[2]  # a fresh tensor costs more to fill than an existing one
    ex6 = run(sys.executable, "exercises/ex6_chunked_chain.py").splitlines()
    assert nums(ex6[1])[-1] < 0.8 * nums(ex6[0])[-1]
