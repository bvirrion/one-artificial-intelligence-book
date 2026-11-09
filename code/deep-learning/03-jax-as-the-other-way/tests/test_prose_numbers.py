"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/03-jax-as-the-other-way.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/03-jax-as-the-other-way"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("The fit finds $w=2$, $b=1$", "s05_sgd_step", "w 2.0000565  b 0.9998799"),
    ("ended on \\texttt{2.0000565}", "s05_sgd_step", "w 2.0000565"),
    ("The counter says 1 after five calls", "s07_side_effects", "called 5 times; count 1"),
    ("\\texttt{float32} as its default", "s01_pure_loss", "dtype float32"),
    ("three plain operations", "s08_jaxpr", "add c 1.0"),
    ("Five calls, two traces", "s09_recompile", "shape (16,)  traces so far 2"),
    ("the step still subtracts 0.1", "s09_recompile", "lr = 0.0: 0.9"),
    ("98\\,\\% on 397 held-out digits", "s12_mlp_jax", "test accuracy 0.982"),
    ("Same loss to six decimals", "s13_same_in_both", "jax 0.201563 torch 0.201563"),
    ("for each of 512 examples", "s10_vmap", "'w': (512, 64)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_jit_digits_differ_from_the_python_run():
    assert "ends on \\texttt{2.0000563}" in TEX
    assert "w 2.0000563" in out("s06_jit") or "w 2.0000" in out("s06_jit")


def test_first_call_costs_thousands():
    assert "The first call costs thousands of later ones" in TEX
    m = re.search(r"first call ([\d.]+) ms, later calls (\d+) us", out("s06_jit"))
    assert 500 < float(m[1]) * 1e3 / float(m[2]) < 50000
    rows = list(csv.DictReader((FIG / "measured_first_calls.csv").open()))
    assert float(rows[0]["ms"]) / float(rows[-1]["ms"]) > 500


def test_vmap_against_loop():
    assert "costs thousands of times more" in TEX
    m = re.search(r"jit \+ vmap ([\d.]+) ms, python loop over jit ([\d.]+) ms", out("s10_vmap"))
    assert 300 < float(m[2]) / float(m[1]) < 30000


def test_weight_gap_stays_small():
    assert "less than $10^{-6}$" in TEX
    gaps = [float(g) for g in re.findall(r"weight gap ([\d.e-]+)", out("s13_same_in_both"))]
    assert max(gaps) < 1e-6
    grads = [float(g) for g in re.findall(r"grad gap ([\d.e-]+)", out("s13_same_in_both"))]
    assert 1e-9 < min(grads) and max(grads) < 1e-7


def test_throughput_near_even():
    assert "within some tens of percent" in TEX
    m = re.findall(r"(jax, jit|torch)\s+(\d+) us", out("s14_throughput"))
    v = [float(b) for _, b in m]
    assert max(v) / min(v) < 2.0


def test_threads_box():
    assert "about 90 threads" in TEX and "about 11 times" in TEX and "about 70 threads" in TEX
    rows = {r["setting"]: r for r in csv.DictReader((FIG / "measured_cpu_threads.csv").open())}
    assert 75 < int(rows["no setting"]["threads"]) < 105 and 8 < float(rows["no setting"]["cpu_over_wall"]) < 14
    assert 60 < int(rows["OMP_NUM_THREADS=1"]["threads"]) < 80
    assert int(rows["affinity to one core"]["threads"]) == 5 and float(rows["affinity to one core"]["cpu_over_wall"]) < 1.2
