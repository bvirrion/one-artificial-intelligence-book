"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/11-optimisers.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/11-optimisers"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("end at 0.2\\,\\% of their size", "s09_l2_in_adam", "0.00001   0.002"),
    ("keep 26\\,\\% of theirs", "s09_l2_in_adam", "0.00315   0.262"),
    ("100 steps to bring $x$ from 10 to 0.21", "s01_zigzag", "step 100  x   0.2077"),
    ("and $x$ by $0.962$", "s01_zigzag", "1 - lr = 0.962"),
    ("the saving reaches 66 times", "s02_momentum", "ratio 65.9"),
    ("the loss stops falling at 1.3 and rises", "s03_too_fast", "loss 1.335 1.316 1.647 1.600 1.406"),
    ("the test score drops to 44\\,\\%", "s03_too_fast", "test 0.440"),
    ("0.3 gives the lowest training loss", "s03_too_fast", "0.537 0.509  test 0.609"),
    ("from 69\\,\\% to 61\\,\\%", "s03_too_fast", "test 0.694"),
    ("raw average is 1.28 after 30 steps", "s04_ema", "step 30  average  1.279"),
    ("it is 4.92 at once", "s04_ema", "4.915"),
    ("the first value itself, 3.874", "s04_ema", "step  1  average  0.039  corrected m / (1 - beta^t)  3.874"),
    ("AdaGrad is within 0.011 of the minimum", "s05_adaptive", "x   0.0111"),
    ("leaves $y$ bouncing at $\\pm0.05$", "s05_adaptive", "y   0.0498"),
    ("Adam is still on its way", "s05_adaptive", "x   0.1557"),
    ("agree to $6\\times10^{-7}$", "s06_adam", "5.6e-07"),
    ("from 2.3 to 13.5 in three steps", "s07_no_correction", "2.32 7.48 13.48"),
    ("0.70 against 0.45", "s07_no_correction", "0.866 0.703"),
    ("0.70 against 0.45", "s07_no_correction", "0.520 0.447"),
    ("70.5\\,\\% against 78.5\\,\\%", "s07_no_correction", "test accuracy 0.705"),
    ("70.5\\,\\% against 78.5\\,\\%", "s07_no_correction", "test accuracy 0.785"),
    ("Adam ends near $+1$", "s12_reddi", "Adam    ends at x = +0.877"),
    ("ends near $-1$", "s12_reddi", "AMSGrad ends at x = -0.851"),
    ("agree exactly", "s10_adamw", "largest difference: 0.0e+00"),
    ("keeps about 98\\,\\% of its size", "s10_adamw", "0.00315   0.980"),
    ("lower by about 0.7 points", "s11_decay_sweep", "weight decay  1.0  mean 0.8219"),
    ("at 81\\,\\% and 79\\,\\%", "s08_fashion", "Adam lr 0.001             mean 0.811  std 0.008"),
    ("at 81\\,\\% and 79\\,\\%", "s08_fashion", "SGD momentum 0.9 lr 0.01  mean 0.789  std 0.008"),
    ("vary by 14 and 10 points", "s08_fashion", "min 0.652  max 0.788"),
    ("vary by 14 and 10 points", "s08_fashion", "min 0.710  max 0.806"),
    ("97\\,\\% at test, and the head never moved", "s13_new_layer", "test accuracy 0.970"),
    ("97\\,\\% at test, and the head never moved", "s13_new_layer", "the head moved by 0.000"),
    ("AdamW decays by 0.01 unless told otherwise", "s14_defaults", "AdamW default weight_decay 0.01"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "$3.16\\,\\eta$" in TEX and 0.1 / math.sqrt(0.001) == pytest.approx(3.162, abs=5e-4)
    assert "4\\,096 weights" in TEX and 64 * 64 == 4096
    assert "$a = 0.05$" in TEX
    assert 1 - 1.9 / 50 * 50 == pytest.approx(-0.9)
    rows = [line.split(",") for line in (FIG / "shrink.csv").read_text().splitlines()[1:]]
    l2 = [float(r[1]) for r in rows]
    assert "from under 0.01 to 0.34" in TEX and max(l2[:2]) < 0.01 and l2[-1] == pytest.approx(0.34, abs=5e-3)
    sweep = out("s11_decay_sweep")
    assert "0.0  mean 0.8279  std 0.0008" in sweep and "0.01  mean 0.8288  std 0.0014" in sweep
    assert "0.1  mean 0.8287  std 0.0015" in sweep
    assert 0.8288 - 0.8219 == pytest.approx(0.007, abs=5e-4)


@pytest.mark.reference
def test_without_correction_at_lr_0_001_does_no_harm():
    """The prose says the uncorrected model at lr 0.001 does no harm here: three epochs, as in s07."""
    import torch
    from lab.images import load_fashion
    from lab.nets import mlp
    from torch.nn import functional as F

    assert "At learning rate 0.001 the same model without correction does no harm here" in TEX
    train_x, train_y, test_x, test_y = load_fashion()
    x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
    scores = []
    for correct in (True, False):
        torch.manual_seed(0)
        model = mlp((784, 128, 10))
        opt = torch.optim.Adam(model.parameters(), lr=0.001) if correct else None
        state = [(torch.zeros_like(p), torch.zeros_like(p)) for p in model.parameters()]
        for _ in range(3):
            for batch in torch.randperm(5000).split(64):
                loss = F.cross_entropy(model(x[batch]), y[batch])
                for p in model.parameters():
                    p.grad = None
                loss.backward()
                if correct:
                    opt.step()
                    continue
                with torch.no_grad():
                    for p, (m, v) in zip(model.parameters(), state, strict=True):
                        m.mul_(0.9).add_(p.grad, alpha=0.1)
                        v.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                        p.sub_(0.001 * m / (v.sqrt() + 1e-8))
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
    assert scores[1] >= scores[0] - 0.01
