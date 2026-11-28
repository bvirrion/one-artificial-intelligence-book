"""The exact numbers chapter 19's solutions quote, rerun: call counts, the in-place error,
FLOP counts at three lengths, the lying schema, our autocast key. The timing exercises
(ex3, ex4, ex7 and the problem) are measured on the laptop and not rerun here."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/19-inside-an-ml-framework.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def one_core():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def run(name):
    env = dict(os.environ, OMP_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1")
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=env, preexec_fn=one_core).stdout
    return " ".join(out.split())


def test_counts():
    ex1 = run("ex1_calls")
    assert "forward: 128 calls; most called: view 25, _unsafe_view 21, t 13" in ex1
    assert "training step: 362 calls; most called: view 70, t 65, mm 35" in ex1
    assert "is 128 ATen calls" in SOL and "is 362" in SOL
    ex2 = run("ex2_leaf_inplace")
    assert "autograd on: RuntimeError: a leaf Variable that requires grad" in ex2
    assert "no_grad: w = [2.0, 2.0, 2.0], requires_grad True" in ex2
    assert "version counter 1" in ex2


def test_flops_and_schema():
    ex5 = run("ex5_flops_length")
    for T, n, share in ((32, "340,525,056", "3.7"), (64, "706,215,936", "7.1"),
                        (128, "1,513,095,168", "13.3")):
        assert f"T {T}: {n} FLOPs, lab.accounting {n}; bmm (attention) {share} %" in ex5
        assert share in SOL
    ex6 = run("ex6_lying_schema")
    assert "scale_lying eager [0.0, 5.0, 10.0, 15.0], compiled [0.0, 6.0, 12.0, 18.0]" in ex6
    assert "scale_honest eager [0.0, 5.0, 10.0, 15.0], compiled [0.0, 5.0, 10.0, 15.0]" in ex6
    ex8 = run("ex8_autocast_key")
    assert "path: mul:Autocast -> mul:CPU" in ex8 and "largest difference 1.5e-04" in ex8
