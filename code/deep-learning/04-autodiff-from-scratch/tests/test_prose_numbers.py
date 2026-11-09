"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/04-autodiff-from-scratch.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/04-autodiff-from-scratch"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the local derivatives are $b$ and $a$", "s02_local_derivatives", "(-3.0, 2.0)"),
    ("so the slope is 20", "s03_chain", "dy/dx 20.0"),
    ("The sort gets $2x + 4x^3 = 114$", "s04_topological", "dy/dx 114.0"),
    ("the other order gets 6", "s04_topological", "in depth-first order instead: dy/dx 6.0"),
    ("Good to about nine digits", "s05_more_ops", "2.5e-09"),
    ("$w = 0.5$", "s07_fit", "dw -0.9151  db 0.9151  dx 0.4576"),
    ("$\\tanh$: $-0.291$", "s07_fit", "one neuron: -0.2913"),
    ("The loss stops near 0.7", "s08_no_reset", "step 60  loss 0.7309"),
    ("$x$ now says 10", "s09_stale", "x 10.0  y 9.0  dy/dx 6.0"),
    ("Half a million nodes", "s11_scalar_cost", "nodes  540673"),
    ("All three agree to about ten digits", "s13_matmul", "1.5e-10"),
    ("wrong with the correct shape", "s14_wrong_transpose", "square, general B   shape (3, 3) correct: False"),
    ("after one step the bias has three entries", "s15_broadcast_bug", "step 1: bias shape (3,)"),
    ("With a batch of 1 nothing shows", "s15_broadcast_bug", "grad shape (1,)  grad [1.]"),
    ("500 programs agree", "s19_property_shapes", "500 random programs"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_scalar_against_array_at_64():
    assert "tens of thousands of times faster at $n=64$" in TEX
    m = re.search(r"n=64 .*?scalar\s+([\d.]+) ms\s+array\s+(\d+) us", out("s11_scalar_cost"))
    assert 1e4 < float(m[1]) * 1e3 / float(m[2]) < 1e6


def test_nan_at_large_logits_only_in_the_built_up_form():
    t = out("s17_xent")
    assert "logits x 800  ops       nan any nan in grad True  stable   40.0000 any nan in grad False" in t
    assert "the built-up form is \\texttt{nan}" in TEX


def test_chart_claims():
    rows = list(csv.DictReader((FIG / "measured_gradient_cost.csv").open()))
    assert "Finite differences beat our scalar engine at every size we ran" in TEX
    both = [r for r in rows if r["scalar"] != "nan" and r["finite"] != "nan"]
    assert len(both) >= 5 and all(float(r["finite"]) < float(r["scalar"]) for r in both)
    assert "thousands of times faster than either at the largest sizes" in TEX
    last = rows[-1]
    assert float(last["finite"]) / float(last["tensor"]) > 1e4
    big = rows[-2]
    assert 2 < float(big["scalar"]) / float(big["scalar_nogc"]) < 10
    assert float(big["scalar_nogc"]) < 1.5 * float(big["finite"])
    assert float(big["scalar"]) / float(big["tensor"]) > 1e3
    assert float(rows[-1]["finite"]) / float(rows[-2]["finite"]) > 10
    assert 3 < float(rows[-2]["scalar_nogc"]) / float(rows[-3]["scalar_nogc"]) < 8
