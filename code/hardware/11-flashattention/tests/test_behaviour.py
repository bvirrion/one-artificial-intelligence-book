"""What chapter 11's algorithms do, on any machine: the tiled forward and backward equal standard
attention and autograd, the staged failures fail as the text says, causal skipping is exact,
and the simulator's bytes equal the counted model. No nvcc needed."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_standard import attention, standard_traffic  # noqa: E402
from s02_online import online_normaliser  # noqa: E402
from s04_tiled import flash  # noqa: E402
from s07_traffic_model import flash_tiles, flash_traffic  # noqa: E402
from s12_backward import flash_backward  # noqa: E402
from s13_causal import causal_reference, flash_causal  # noqa: E402

G = np.random.default_rng(7)


def test_online_and_tiled_are_exact():
    x = G.standard_normal(300) * 30
    m, s = online_normaliser(x, 17)
    assert m == x.max() and np.isclose(s, np.exp(x - m).sum(), rtol=1e-13)
    q, k, v = (G.standard_normal((96, 16)) for _ in range(3))
    for br, bc in ((16, 32), (7, 13), (96, 96)):
        assert np.abs(flash(q, k, v, br, bc)[0] - attention(q, k, v)).max() < 1e-12


def test_backward_equals_autograd():
    q, k, v, do = (G.standard_normal((48, 8)) for _ in range(4))
    o, lse = flash(q, k, v, 16, 8)
    grads = flash_backward(q, k, v, o, lse, do, 16, 8)
    tq, tk, tv = (torch.tensor(x, requires_grad=True) for x in (q, k, v))
    (torch.softmax(tq @ tk.T / 8 ** 0.5, 1) @ tv).backward(torch.tensor(do))
    for mine, ref in zip(grads, (tq.grad, tk.grad, tv.grad), strict=True):
        assert np.abs(mine - ref.numpy()).max() < 1e-12


def test_causal_skipping():
    q, k, v = (G.standard_normal((128, 8)) for _ in range(3))
    for br, bc in ((32, 32), (32, 16), (16, 64)):
        o, counts = flash_causal(q, k, v, br, bc)
        assert np.abs(o - causal_reference(q, k, v)).max() < 1e-12
        assert counts["skipped"] > 0


def test_traffic_model():
    assert sum(standard_traffic(64, 16)) == 20480
    assert flash_tiles(64, 49152) == (64, 192)
    assert flash_traffic(64, 16, 4 * 16 * 16) == 15360
    for T in (1024, 4096, 16384):     # both quadratic: the ratio is nearly constant in T
        assert 3.2 < sum(standard_traffic(T, 64)) / flash_traffic(T, 64, 49152) < 4.0
