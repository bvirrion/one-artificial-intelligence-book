"""What the chapter claims about the mechanisms, DP-SGD, the accountant and federated learning, checked fast without
cached models (CI): the digits are bundled with scikit-learn, and every network here trains in seconds."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lab.dp import clip_and_sum, dp_step, fedavg, laplace, per_example_grads, rdp_epsilon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import TEST, TRAIN, X, Y, clients, invert, net  # noqa: E402


def test_the_split_and_the_network():
    assert len(TRAIN) == 1437 and len(TEST) == 360 and not set(TRAIN.tolist()) & set(TEST.tolist())
    assert sum(p.numel() for p in net().parameters()) == 2410 and float(X.max()) == 1.0


def test_laplace_noise_on_a_count_has_sd_root_two_over_eps():
    rng = np.random.default_rng(1)
    for eps in (1.0, 0.1):
        assert np.std(laplace(np.zeros(200_000), 1, eps, rng)) == pytest.approx(math.sqrt(2) / eps, rel=0.02)


def test_the_gaussian_noise_multiplier_for_one_answer():
    assert round(math.sqrt(2 * math.log(1.25 / 1e-5)) / 0.1, 2) == 48.45


def test_per_example_clipping_bounds_one_digits_pull_and_batch_clipping_does_not():
    x, y = X[TRAIN[:63]], Y[TRAIN[:63]]
    odd_x, odd_y = X[TRAIN[63:64]] * 50, (Y[TRAIN[63:64]] + 5) % 10
    moves = {}
    for where in ("example", "batch"):
        ends = []
        for xs, ys in ((x, y), (torch.cat([x, odd_x]), torch.cat([y, odd_y]))):
            m = net()
            dp_step(m, F.cross_entropy, xs, ys, 1.0, 0.0, 1.0, torch.Generator(), 64, where)
            ends.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
        moves[where] = float((ends[1] - ends[0]).norm())
    assert moves["example"] <= 1.0 / 64 + 1e-6 and moves["batch"] > 0.5


def test_clipping_leaves_the_direction_of_each_gradient():
    grads = per_example_grads(net(), F.cross_entropy, X[TRAIN[:4]], Y[TRAIN[:4]])
    total, norms = clip_and_sum({k: v[:1] for k, v in grads.items()}, 0.5)
    first = torch.cat([v[0].flatten() for v in grads.values()])
    clipped = torch.cat([v.flatten() for v in total.values()])
    assert float(clipped.norm()) == pytest.approx(0.5, rel=1e-5)
    assert torch.allclose(clipped / clipped.norm(), first / first.norm(), atol=1e-5)
    assert norms.shape == (1,)


def test_the_accountant_reproduces_abadi_et_al_moments_accountant():
    assert round(rdp_epsilon(0.01, 4.0, 10_000, 1e-5)[0], 2) == 1.26


def test_one_update_on_one_digit_gives_it_back_and_clipping_does_not_hide_it():
    digit = X[TRAIN[0]]
    for clip in (None, 0.05):
        start = net()
        before = {k: v.clone() for k, v in start.state_dict().items()}
        model = fedavg(start, [(X[TRAIN[:1]], Y[TRAIN[:1]])], rounds=1, local_steps=1, lr=0.1, seed=0, batch=1,
                       clip=clip)
        dw = model.state_dict()["0.weight"] - before["0.weight"]
        db = model.state_dict()["0.bias"] - before["0.bias"]
        assert torch.allclose(invert(dw, db), digit, atol=1e-5)


def test_skewed_clients_hold_one_or_two_digits_and_same_clients_all_ten():
    held = [len(set(ys.tolist())) for _, ys in clients("skewed")]
    assert min(held) >= 1 and max(held) <= 2
    assert all(len(set(ys.tolist())) == 10 for _, ys in clients("same"))
    assert sum(len(ys) for _, ys in clients("same", n=200)) == 1437
    with pytest.raises(ValueError):
        clients("sorted")


def test_randomized_response_variance():
    p = math.e / (1 + math.e)
    assert round(math.sqrt(1000 * p * (1 - p) / (2 * p - 1) ** 2), 1) == 30.3
