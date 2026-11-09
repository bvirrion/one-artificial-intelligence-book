"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/09-initialisation.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("gradients are $10^{-20}$", "s13_explode", "1.04e-20"),
    ("the first loss is $2\\times10^{22}$", "s13_explode", "first loss 2.384e+22"),
    ("At 10 the first loss is \\texttt{nan}", "s13_explode", "std 10.0000  first loss nan"),
    ("within $3\\times10^{-7}$", "s01_symmetry", "2.68e-07"),
    ("weights moved by 0.3", "s01_symmetry", "moved 0.298"),
    ("reached 51\\,\\%", "s01_symmetry", "8.49e-01  accuracy 0.514"),
    ("It is $10^{-8}$ by layer ten", "s02_small_start", "layer 10  1.048e-08"),
    ("86\\,\\% of the outputs", "s03_large_start", "beyond 0.99 in size 0.867"),
    ("average slope of tanh is 0.05", "s03_large_start", "mean slope 5.01e-02"),
    ("by a factor 2.98 per layer, against 2.92 predicted", "s04_gradients", "grows by 2.98 per layer"),
    ("by a factor 2.98 per layer, against 2.92 predicted", "s04_gradients", "std 16: 2.92"),
    ("to $2\\times10^{9}$ at the first layer", "s04_gradients", "1.98e+09"),
    ("settles near 0.5 instead of growing", "s05_forward_variance", "measured   0.5231"),
    ("wrong by $\\sqrt{32}$", "s06_backward_variance", "fan in                   0.998                  0.180"),
    ("wrong by $\\sqrt{32}$", "s06_backward_variance", "fan out                  5.646                  1.018"),
    ("$2.3\\times10^{-6}$ at layer 20", "s08_xavier_relu", "layer 20  Var(y) 2.311e-06"),
    ("drifts to 2.4", "s08_xavier_relu", "layer 20  Var(y) 2.424e+00"),
    ("Kaiming reaches 67\\,\\% on two", "s09_deep_relu", "depth 30  Kaiming  0.287  0.673  0.668"),
    ("stays at chance on two seeds out of three", "s09_deep_relu", "depth 30  Xavier   0.100  0.100  0.178"),
    ("$n\\mathrm{Var}(w) = 1/3$, not 2", "s10_default", "n Var(w) = 0.333"),
    ("Kaiming reaches 97.5\\,\\%", "s10_default", "depth 10, Kaiming  test accuracy 0.975"),
    ("a floor near 0.03", "s10_default", "10 2.87e-02, 20 2.60e-02"),
    ("never moves the first layer at all", "s14_new_tensor", "first layer moved by 0.000"),
    ("stretches one direction by 2.7", "s12_orthogonal", "2.74e+00 2.26e-09"),
    ("eight times lower", "s12_orthogonal", "1.985 -> 0.102"),
    ("eight times lower", "s12_orthogonal", "1.257 -> 0.853"),
    ("from 2.303 to 2.301 and stops", "s11_dead", "entropy of the training labels: 2.301"),
    ("78\\,\\% of the third layer starts dead, and 17\\,\\%", "s11_dead", "dead 0.20 0.47 0.78"),
    ("78\\,\\% of the third layer starts dead, and 17\\,\\%", "s11_dead", "dead 0.22 0.25 0.17"),
    ("worst of the two Xavier starts at 0.1", "s07_xavier_tanh", "Xavier, gain 5/3  lr  0.1  0.293  0.270"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_layer_ratio_is_about_six():
    assert "divides the signal by about 6" in TEX
    values = [float(v) for v in re.findall(r"layer\s+\d+\s+([\d.e+-]+)", out("s02_small_start"))]
    assert 5.5 < values[0] / values[1] < 7


def test_xavier_halving_matches_two_to_the_nineteen():
    assert 2**-19 == pytest.approx(1.9e-6, abs=1e-7)
