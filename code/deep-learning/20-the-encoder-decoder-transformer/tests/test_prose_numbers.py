"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "20-the-encoder-decoder-transformer"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("Its loss falls from 0.368 to 0.237, and it tags 73.6\\,\\% of the words right", "s13_batch_first",
     "batch_first=False: loss 0.368 -> 0.237; words right 0.736, the object's 0.487"),
    ("it scores 48.7\\,\\%, a coin toss", "s13_batch_first", "the object's 0.487"),
    ("One keyword, \\texttt{batch\\_first=True}, gives 100\\,\\%", "s13_batch_first",
     "batch_first=True: loss 0.087 -> 0.000; words right 1.000, the object's 1.000"),
    ("picks the right next word 97.8\\,\\% of the time and writes only 83.8\\,\\% of its sentences right",
     "s10_free_running", "step 300: tokens, teacher-forced 0.978; free: tokens 0.889, sentences 0.838"),
    ("43 source words and 33 target words", "s01_toylang", "43 source words, 33 target words, and <pad> <s> </s>"),
    ("``a horse follows some foxes'' is ``uma kitsu ka o tsuku''", "s01_toylang",
     "a horse follows some foxes\n    -> uma kitsu ka o tsuku"),
    ("75.8\\,\\% of the nouns are tagged right: 99.0\\,\\% of the sentences when the nouns differ in number,"
     " 28.2\\,\\% when they do not", "s02_no_position",
     "nouns tagged right: 0.758\nsentences with nouns of different numbers (0.52): 0.990 tagged right; the others: 0.282"),
    ("Every noun tagged right", "s03_position", "nouns tagged right: 1.000"),
    ("changing position 3 moves only position 3's output", "s04_feed_forward",
     "the outputs moved by [0.0, 0.0, 0.0, 0.47, 0.0]"),
    ("2\\,099\\,712 parameters, twice the attention's 1\\,050\\,624", "s04_feed_forward",
     "2099712 parameters, against 1050624 for 8 heads"),
    ("the output has mean 0.00 and spread 1.00; normalising first, it keeps the input's spread, 3.01",
     "s05_encoder_layer", "output: mean 0.00, spread 1.00\nnormalising first: output spread 3.01"),
    ("25\\,472 parameters for two layers of width 32", "s06_encoder", "parameters 25472"),
    ("18\\,915\\,328, the same count as PyTorch's encoder", "s06_encoder",
     "the paper's encoder, N 6 and d 512: 18915328 parameters\nnn.Transformer's encoder: 18915328 parameters"),
    ("25\\,225\\,216 parameters, as PyTorch's does", "s07_decoder_layer",
     "the paper's decoder: 25225216 parameters; nn.Transformer's: 25225216"),
    ("63\\,940 parameters", "s08_causal", "parameters: 63940"),
    ("the check fails at the first position", "s08_causal", "an output at or before position 0 depends on later tokens"),
    ("The rate rises to 0.00883 at step 400", "s09_train", "step 400: rate 0.00883"),
    ("the loss stops at 0.667", "s09_train", "step 600: rate 0.00721, loss 0.667, token accuracy 1.000"),
    ("the accuracy dips from 0.998 at step 350 to 0.988 at step 400", "s10_free_running",
     "step 350: tokens, teacher-forced 0.998"),
    ("0.988 at step 400", "s10_free_running", "step 400: tokens, teacher-forced 0.988"),
    ("At step 250, 91.5\\,\\% of the words are right with teacher forcing and 63.4\\,\\% of the sentences",
     "s10_free_running", "step 250: tokens, teacher-forced 0.915; free: tokens 0.732, sentences 0.634; p^T 0.433"),
    ("The free-running token accuracy is lower still, 88.9\\,\\% at step 300", "s10_free_running", "free: tokens 0.889"),
    ("at step 250 it is 63.4\\,\\% against 43.3\\,\\%", "s10_free_running", "sentences 0.634; p^T 0.433"),
    ("Both orders agree with \\texttt{nn.Transformer} to $7.2\\times10^{-7}$", "s11_library",
     "norm_first=True: from nn.Transformer 7.2e-07"),
    ("moves the outputs by 1.8 and 0.26", "s11_library", "passed as is 2.6e-01"),
    ("1.8 and 0.26", "s11_library", "norm_first=False: from nn.Transformer 7.2e-07; our mask (True = allowed) passed as is 1.8e+00"),
    ("the mask built for the target's length, 19, instead of the decoder input's, 18", "s12_mask_size",
     "The shape of the 2D attn_mask is torch.Size([19, 19]), but should be (18, 18)."),
    ("With a padding mask, the default fails at once", "s13_batch_first",
     "with a padding mask: AssertionError: Expected key_padded_mask.shape[0] to be 9, but got 64"),
    ("$d = 32$ with 2 layers is the only size that writes every test sentence right", "s14_sweep",
     "d 32, N 2:  63940 parameters"),
    ("the largest, $d = 64$ with 4 layers, writes 84.9\\,\\%", "s14_sweep", "sentences 0.849"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def sweep():
    rows = {}
    for line in out("s14_sweep").splitlines()[1:]:
        head, rest = line.split(":", 1)
        d, N = int(head.split()[1].rstrip(",")), int(head.split()[3])
        seconds = float(rest.split(",")[1].split()[0])
        sentences = float(rest.rsplit("sentences", 1)[1])
        rows[(d, N)] = seconds, sentences
    return rows


def test_sweep_claims_hold_in_the_captured_run():
    rows = sweep()
    assert [k for k, (_, s) in rows.items() if s == 1.0] == [(32, 2)]
    assert "take more than three times as long" in TEX and rows[(64, 4)][0] > 3 * rows[(32, 2)][0]


def test_derived_numbers():
    assert "$8d^2 + 5d$ parameters against attention's $4d^2 + 4d$" in TEX
    d = 32
    assert 2 * d * 4 * d + 4 * d + d == 8 * d * d + 5 * d == 8352
    K, eps = 36, 0.1
    top, rest = 1 - eps + eps / K, eps / K
    floor = -top * math.log(top) - (K - 1) * rest * math.log(rest)
    assert "the target's own entropy, 0.665 here" in TEX and round(floor, 3) == 0.665
    assert round(32**-0.5 * 400**-0.5, 5) == 0.00884


def test_figure_data_matches_the_steps():
    rows = list(csv.DictReader((FIG / "gap.csv").open()))
    assert len(rows) == 12 and rows[5] == {"step": "300", "forced": "0.978", "free": "0.889", "sentences": "0.838",
                                          "independent": "0.801"}
    rate = list(csv.DictReader((FIG / "rate.csv").open()))
    peak = max(rate, key=lambda r: float(r["d32"]))
    assert 390 <= int(peak["step"]) <= 410
    assert math.isclose(float(peak["d32"]) / float(peak["d64"]), math.sqrt(2), rel_tol=1e-3)
