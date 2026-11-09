"""The chapter's functions on small generated data: no download, no cached run."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_detector import negative_cosine, spread  # noqa: E402
from s02_simsiam import DEFAULT, encoder, predictor, projector, simsiam  # noqa: E402
from s04_train import find  # noqa: E402
from s05_momentum import byol  # noqa: E402
from s07_vicreg import covariance, directions, variance, vicreg, vicreg_loss  # noqa: E402
from s08_mae import MAE, mae, mae_loss, patches, scores, textures  # noqa: E402

SMALL = {**DEFAULT, "steps": 2, "batch": 16}


def gaussian(n, d, seed=0):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


def test_negative_cosine_is_minus_one_for_a_constant_and_plus_one_for_opposites():
    z = gaussian(8, 64)
    assert negative_cosine(torch.ones(8, 64), torch.ones(8, 64)).item() == pytest.approx(-1)
    assert negative_cosine(z, -3 * z).item() == pytest.approx(1)


def test_spread_reads_one_over_root_d_for_a_cloud_and_zero_for_a_constant():
    assert spread(gaussian(20_000, 64)) == pytest.approx(64 ** -0.5, rel=0.01)
    assert spread(torch.ones(100, 64)) == pytest.approx(0, abs=1e-7)
    four = torch.cat([gaussian(20_000, 4), torch.zeros(20_000, 60)], 1)
    assert spread(four) == pytest.approx(4 ** 0.5 / 64, rel=0.01)


def test_spread_ignores_the_length_of_each_row():
    z = gaussian(500, 64)
    lengths = 1 + 9 * torch.rand(500, 1, generator=torch.Generator().manual_seed(1))
    assert spread(z * lengths) == pytest.approx(spread(z), rel=1e-5)


def test_heads_have_the_stated_shapes():
    assert projector()(gaussian(4, 128)).shape == (4, 64)
    assert isinstance(projector(output_bn=True)[-1], torch.nn.BatchNorm1d)
    assert not isinstance(projector()[-1], torch.nn.BatchNorm1d)
    assert predictor()(gaussian(4, 64)).shape == (4, 64)


def test_the_stop_gradient_halves_the_gradient_when_there_is_no_predictor():
    def grads(stop):
        z1, z2 = gaussian(16, 64, 0).requires_grad_(), gaussian(16, 64, 1).requires_grad_()
        t1, t2 = (z1.detach(), z2.detach()) if stop else (z1, z2)
        ((negative_cosine(z1, t2) + negative_cosine(z2, t1)) / 2).backward()
        return torch.cat([z1.grad, z2.grad])
    assert torch.allclose(grads(True), grads(False) / 2, atol=1e-7)


def test_trainers_run_and_call_the_monitor_before_each_step_and_at_the_end():
    x, _ = textures(32, seed=0)
    for trainer, extra in ((simsiam, {}), (simsiam, {"stop": False, "predictor": False}),
                           (byol, {"tau": 0.99}), (vicreg, {})):
        seen = []
        nets, losses = trainer({**SMALL, **extra}, x, lambda step, f, g, seen=seen: seen.append(step))
        assert seen == [0, 1, 2] and len(losses) == 2 and "encoder" in nets


def test_simsiam_with_the_stop_gradient_differs_from_without():
    x, _ = textures(32, seed=0)
    held, _ = simsiam({**SMALL, "steps": 3}, x, lambda *_: None)
    free, _ = simsiam({**SMALL, "steps": 3, "stop": False}, x, lambda *_: None)
    a, b = held["projector"][0].weight, free["projector"][0].weight
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("tau", [0.0, 0.5, 1.0])
def test_the_target_is_the_moving_average_of_the_online_network(tau):
    x, _ = textures(32, seed=0)
    start = torch.nn.Sequential(encoder(3, 0), projector(False, 0)).state_dict()
    nets, _ = byol({**SMALL, "steps": 1, "tau": tau}, x, lambda *_: None)
    online = torch.nn.Sequential(nets["encoder"], nets["projector"]).state_dict()
    for name, value in nets["target"].named_parameters():
        assert torch.allclose(value, tau * start[name] + (1 - tau) * online[name], atol=1e-6)


def test_variance_term_is_zero_above_unit_spread_and_positive_when_collapsed():
    assert variance(3 * gaussian(1_000, 8)).item() == 0
    assert variance(torch.ones(100, 8)).item() == pytest.approx(1 - 1e-2, abs=1e-4)


def test_covariance_term_sees_correlated_dimensions():
    z = gaussian(5_000, 8)
    assert covariance(z).item() < 0.01
    assert covariance(torch.cat([z[:, :4], z[:, :4]], 1)).item() > 0.4


def test_vicreg_loss_is_small_for_matching_spread_out_decorrelated_views():
    z = 2 * gaussian(5_000, 8)
    assert vicreg_loss(z, z).item() < 0.1 and vicreg_loss(z, -z).item() > 100


def test_directions_counts_the_dimensions_in_use():
    assert directions(gaussian(2_000, 4) @ gaussian(4, 64, 1)) == 4
    assert directions(gaussian(5_000, 64)) > 55


def test_patches_cut_four_by_four_squares_in_row_order():
    x, _ = textures(2, seed=0)
    p = patches(x)
    assert p.shape == (2, 64, 48)
    assert torch.equal(p[:, 0], x[:, :, :4, :4].flatten(1))
    assert torch.equal(p[:, 1], x[:, :, :4, 4:8].flatten(1))
    assert torch.equal(p[:, 8], x[:, :, 4:8, :4].flatten(1))


def test_mae_hides_the_stated_share_and_never_reads_hidden_pixels():
    model, (x, _) = MAE().eval(), textures(4, seed=0)
    rebuilt, tokens, hidden = model.rebuild(x, 0.75, torch.Generator().manual_seed(0))
    assert rebuilt.shape == tokens.shape and hidden.sum(1).tolist() == [48] * 4
    changed = patches(x).masked_fill(hidden[..., None], 0.5)
    images = changed.reshape(4, 8, 8, 3, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape(4, 3, 32, 32)
    again, _, hidden2 = model.rebuild(images, 0.75, torch.Generator().manual_seed(0))
    assert torch.equal(hidden, hidden2) and torch.allclose(rebuilt, again, atol=1e-6)


def test_mae_loss_counts_hidden_patches_only_when_asked():
    rebuilt, tokens = torch.zeros(1, 4, 2), torch.tensor([[[1.0, 1], [0, 0], [0, 0], [0, 0]]])
    hidden = torch.tensor([[True, False, False, False]])
    assert mae_loss(rebuilt, tokens, hidden).item() == 1
    assert mae_loss(rebuilt, tokens, hidden, hidden_only=False).item() == 0.25


def test_mae_trainer_returns_the_model_and_one_loss_per_step():
    x, _ = textures(16, seed=0)
    nets, losses = mae({**SMALL, "ratio": 0.75, "hidden_only": True, "lr": 1e-3}, x, None)
    assert len(losses) == 2 and set(nets) == {"mae"}


def test_the_mean_colour_guess_does_not_depend_on_the_model():
    error0, guess0 = scores(MAE(seed=0).eval())
    error1, guess1 = scores(MAE(seed=1).eval())
    assert guess0 == pytest.approx(guess1, abs=1e-7) and 0 < guess0 < 0.2 and error0 != error1


def test_find_resolves_the_chapter_trainers():
    for name in ("s02_simsiam:simsiam", "s05_momentum:byol", "s07_vicreg:vicreg", "s08_mae:mae"):
        assert callable(find(name))
