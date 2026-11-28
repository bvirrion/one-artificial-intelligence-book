"""The numbers chapter 15's solutions quote. All are exact (graphs, counts, guards) except
ex8's times, a `reference` test of this machine checked by ordering and bands."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/15-graphs-and-tracing.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def test_calls_leaves_traces():
    ex1 = run("ex1_model_calls")
    assert "forward, no grad : 128 calls" in ex1 and "forward and backward: 132 calls" in ex1
    assert "128 calls at torch's function layer" in SOL and "of its loss 132" in SOL
    ex2 = run("ex2_leaves")
    assert "feed-forward Tracer: ['module 0', 'module 1', 'module 2']" in ex2
    assert "feed-forward Inside: ['linear', 'gelu', 'linear']" in ex2
    ex3 = run("ex3_trace_lengths")
    assert "warnings: ['FutureWarning']" in ex3 and ex3.count("eager 0.0e+00") == 4


def test_dynamo():
    ex4 = run("ex4_explain_model")
    assert "forward : 1 graphs, 0 breaks, 110 nodes" in ex4
    assert "loss : 1 graphs, 0 breaks, 113 nodes" in ex4
    assert "training step: 2 graphs, 1 breaks, 1385 nodes" in ex4
    assert "break: Unsupported Tensor.backward() call" in ex4
    ex5 = run("ex5_guards")
    assert ex5.count("compiled a graph") == 6 and ex5.endswith("6 graphs")
    ex6 = run("ex6_one_graph")
    for phrase in ("dynamic=False : 8 graphs, 4 calls eager", "default (automatic) : 2 graphs",
                   "mark_dynamic first : 1 graphs", "padded to 32, static : 4 graphs",
                   "FailOnRecompileLimitHit at graph 9"):
        assert phrase in ex6, phrase
    pb = run("pb_stream")
    first, padded = pb.split("padded to 8 x 128")
    assert first.count("compiled") == 7 and first.endswith("7 graphs ")
    assert "GLOBAL_STATE changed: grad_mode" in first and padded.strip().endswith("1 graphs")
    assert "5,506 real positions became 10,240, 1.86 times" in SOL
    assert sum(B * T for B, T in [(8, 128), (8, 128), (8, 64), (8, 100), (8, 37), (4, 128),
                                  (4, 64), (8, 1), (1, 50), (8, 128)]) == 5506


def test_cse_random():
    ex7 = run("ex7_cse_random")
    assert "after s11's cse : 4 nodes, std of the output 0.0000" in ex7
    assert "fx's is_impure on the draws: [True, True]" in ex7
    std = float(re.search(r"as traced : 5 nodes, std of the output ([\d.]+)", ex7)[1])
    assert abs(std - (2 / 12) ** 0.5) < 0.01 and f"{std:.4f}" in SOL


@pytest.mark.reference
def test_breaks_measured():
    ex8 = run("ex8_breaks")
    t = [float(x) for x in re.findall(r"graphs: +([\d.]+) us", ex8)]
    assert len(t) == 5 and t[0] < t[1] < t[3] < t[4]
