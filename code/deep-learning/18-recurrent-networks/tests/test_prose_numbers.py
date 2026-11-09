"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "18-recurrent-networks"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("With 20, it guesses: 11.6\\,\\% right", "s08_delay", "RNN, lag  20: accuracy 0.116"),
    ("Change one number in how it starts, and it answers at 100", "s11_forget_bias",
     "LSTM, forget bias 4.0: lag 100: accuracy over three seeds 1.000 1.000 0.870"),
    ("Symbols 0 and 3 appear twice and get twice the gradient", "s01_embedding", "gradient row sums: [6.0, 3.0, 0.0, 6.0, 3.0]"),
    ("The lookup equals the one-hot product exactly", "s01_embedding", "one-hot @ table against the lookup: 0.0e+00"),
    ("The loop and \\texttt{nn.RNN} agree to $6\\times10^{-8}$", "s02_cell", "by hand against nn.RNN: 6.0e-08"),
    ("The 72 parameters serve every step", "s02_cell", "72 parameters, the same at all 5 steps"),
    ("The loss starts at 4.381, next to $\\ln 79 = 4.369$", "s03_char_model", "79 characters, ln 79 = 4.369"),
    ("The loss starts at 4.381", "s03_char_model", "step     0  loss 4.381"),
    ("falls to about 1.7", "s03_char_model", "step  1500  loss 1.703"),
    ("$10^{-3}$ at a lag of 10, $5\\times10^{-10}$ at 29", "s04_bptt", "lag 10: |dloss/dh| at step 19 = 9.8e-04"),
    ("$5\\times10^{-10}$ at 29", "s04_bptt", "lag 29: |dloss/dh| at step  0 = 5.0e-10"),
    ("At $\\rho = 0.5$ the gradient falls to $2\\times10^{-16}$ by lag 50", "s05_radius",
     "spectral radius 0.50: |dloss/dh| at lags 0, 10, 20, 50, 99:  8.0e+00  3.6e-03  1.8e-06  2.0e-16  9.6e-33"),
    ("At $\\rho = 1$ it still falls, to $3\\times10^{-7}$ at lag 99", "s05_radius", "1.6e-03  3.0e-07"),
    ("At $\\rho = 1.5$ it grows, to 56", "s05_radius", "1.7e+01  2.8e+01  5.6e+01"),
    ("The median gradient norm is 3.58; one step had $4\\times10^{6}$", "s06_explode",
     "gradient norm: median 3.58, largest five 6e+00 9e+00 3e+01 2e+02 4e+06"),
    ("then jumps to 15 and beyond", "s06_explode", "step   300  loss 14.960"),
    ("at a loss of 15 to 24", "s06_explode", "step   600  loss 23.724"),
    ("the loss falls to about 1.75", "s07_clip", "step  1200  loss 1.745"),
    ("Our function agrees with PyTorch's to $5\\times10^{-8}$", "s07_clip", "by hand against clip_grad_norm_: 4.5e-08"),
    ("Here the clipped run's median norm is 0.43", "s07_clip", "gradient norm: median 0.43"),
    ("Perfect at a delay of 10; chance at 20 and 50", "s08_delay", "RNN, lag  50: accuracy 0.110"),
    ("agrees with \\texttt{nn.LSTM} to $6\\times10^{-8}$, with four times the parameters", "s09_lstm_by_hand",
     "288 parameters, four times nn.RNN's 72"),
    ("perfect at a delay of 10, chance at 20 and 50, for all three seeds", "s10_lstm_delay",
     "LSTM lag 20: accuracy over three seeds 0.124 0.122 0.103"),
    ("At biases 0 and 1, chance for every seed. At 2, one seed of three learns the task", "s11_forget_bias",
     "LSTM, forget bias 2.0: lag 100: accuracy over three seeds 1.000 0.130 0.127"),
    ("At biases 0 and 1, chance for every seed", "s11_forget_bias",
     "LSTM, forget bias 1.0: lag 100: accuracy over three seeds 0.121 0.130 0.131"),
    ("the GRU 10 and 20", "s12_gru", "GRU  gate bias default: lags 10-100: 1.000 1.000 0.134 0.114 0.127"),
    ("both gated cells learn every delay up to 100", "s12_gru", "GRU  gate bias     4.0: lags 10-100: 1.000 1.000 1.000 1.000 1.000"),
    ("The GRU has three quarters of the LSTM's parameters", "s12_gru", "{'RNN': 5248, 'GRU': 15744, 'LSTM': 20992}"),
    ("The first step trains; the second crashes in \\texttt{backward}", "s13_carry_state",
     "RuntimeError: Trying to backward through the graph a second time"),
    ("to a batch loss of 1.637 at step 1\\,500 against 1.703 for random windows", "s14_detach", "step  1500  loss 1.637"),
    ("With windows of 40 and of 10, which no gradient from the GO step to the first symbol can cross, 96 to 99\\,\\% and 61 to 100\\,\\%",
     "s15_window", "LSTM, forget bias 4, lag 50, window 40: accuracy 0.962 0.990 0.989"),
    ("61 to 100\\,\\%", "s15_window", "LSTM, forget bias 4, lag 50, window 10: accuracy 1.000 0.614 0.861"),
    ("With the whole sequence in one window, 100\\,\\% for all three seeds", "s15_window",
     "LSTM, forget bias 4, lag 50, window all: accuracy 1.000 1.000 1.000"),
    ("the loss as reported falls from 1.017 to 0.371", "s16_padding",
     "padded to 451, unmasked: loss as reported 0.371, on real characters only 1.769"),
    ("while the loss on real characters rises from 1.623 to 1.769", "s16_padding",
     "padded to 151, unmasked: loss as reported 1.017, on real characters only 1.623"),
    ("Masked, both lengths give 1.623", "s16_padding",
     "padded to 451, masked  : loss as reported 1.623, on real characters only 1.623"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "a factor of about 2 at every step" in TEX and round(1 / (5.0e-10 / 3.5) ** (1 / 29), 1) == 2.2
    assert "$0.982^{100} = 0.16$" in TEX and round(1 / (1 + math.exp(-4)), 3) == 0.982
    assert round(0.982**100, 2) == 0.16
    assert "Twenty halvings are a factor of $10^{-6}$" in TEX and round(math.log10(0.5**20)) == -6
    assert "by 0.146 nats per character" in TEX and round(1.769 - 1.623, 3) == 0.146
    assert "with a quarter fewer parameters" in TEX and 15744 / 20992 == 0.75
    assert "one step had $4\\times10^{6}$" in TEX and "a million times the median" in TEX
    assert round(math.log10(4e6 / 3.58)) == 6


def test_figure_data_matches_the_steps():
    rows = list(csv.DictReader((FIG / "lags.csv").open()))
    assert [r["RNN"] for r in rows] == "1.000 0.116 0.123 0.110 0.110".split()
    assert [r["LSTMbias"] for r in rows] == ["1.000"] * 5 and [r["GRUbias"] for r in rows] == ["1.000"] * 5
    radius = list(csv.DictReader((FIG / "radius.csv").open()))
    assert len(radius) == 100
    for lag, name, printed in ((10, "rho05", "3.6e-03"), (50, "rho10", "1.6e-03"), (99, "rho15", "5.6e+01")):
        assert f"{float(radius[lag][name]):.1e}" == printed and printed in out("s05_radius")
    assert all(float(radius[k]["rho05"]) <= 8 * 0.5**k * (1 + 1e-3) for k in range(100))
