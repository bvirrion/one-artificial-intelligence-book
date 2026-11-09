"""The chapter's functions on small generated data: no download, no cached run."""
import math
import sys
from pathlib import Path

import pytest
import torch
from lab.probe import linear_probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_views import FREQUENCIES, augment, cosines, flip, recolour, rotate, shift, textures  # noqa: E402
from s02_matrix import encoder, head, similarities  # noqa: E402
from s03_infonce import info_nce, info_nce_by_hand  # noqa: E402
from s04_train import DEFAULT, codes, find, train  # noqa: E402
from s10_sameness import COLOURS, coloured_shapes, reorder, zoom  # noqa: E402
from s12_collapse import positives_only  # noqa: E402


def test_textures_are_seeded_in_range_and_balanced():
    x, y = textures(400, seed=3)
    again, same = textures(400, seed=3)
    assert torch.equal(x, again) and torch.equal(y, same)
    assert x.shape == (400, 3, 32, 32) and 0 <= x.min() and x.max() <= 1
    assert set(y.tolist()) == set(range(2 * len(FREQUENCIES)))


def test_the_class_sets_the_frequency():
    """The strongest spatial frequency of a stripe image grows with its class."""
    x, y = textures(400, seed=0, noise=0.0)
    grey = x.mean(1) - x.mean((1, 2, 3))[:, None, None]
    power = torch.fft.fft2(grey).abs()
    k = torch.fft.fftfreq(32) * 32
    radius = (k[:, None] ** 2 + k[None, :] ** 2).sqrt()
    peak = radius.flatten()[power.flatten(1).argmax(1)]
    stripes = [peak[y == c].median().item() for c in (0, 2, 4, 6)]
    assert stripes == sorted(stripes) and stripes[-1] > 2 * stripes[0]


def test_augmentations_keep_shape_and_range():
    x, _ = textures(16, seed=1)
    g = torch.Generator().manual_seed(0)
    for f in (shift, flip, rotate, recolour, augment):
        out = f(x, g)
        assert out.shape == x.shape and 0 <= out.min() and out.max() <= 1


def test_four_quarter_turns_and_two_flips_are_the_identity():
    x, _ = textures(4, seed=1)
    assert torch.equal(torch.rot90(x, 4, (2, 3)), x)
    assert torch.equal(x.flip(3).flip(3), x)


def test_recolour_can_invert_a_channel():
    x = torch.full((200, 3, 4, 4), 0.9)
    out = recolour(x, torch.Generator().manual_seed(0))
    assert (out < 0.5).any() and (out > 0.5).any()


def test_recolour_greys_one_view_in_five_and_keeps_it_grey():
    x, _ = textures(1_000, seed=1)
    out = recolour(x, torch.Generator().manual_seed(0))
    grey = (out.max(1).values - out.min(1).values).flatten(1).max(1).values < 1e-6
    assert 0.15 < grey.float().mean() < 0.25


def test_cosines_are_row_by_row():
    a = torch.rand(5, 3, 4, 4)
    assert torch.allclose(cosines(a, a), torch.ones(5), atol=1e-6)


def test_encoder_and_head_shapes():
    f, h = encoder(), head()
    x, _ = textures(3, seed=0)
    assert f(x).shape == (3, 128) and h(f(x)).shape == (3, 64)
    assert encoder(1)(torch.rand(2, 1, 8, 8)).shape == (2, 128)
    assert encoder(3)(torch.rand(2, 3, 16, 16)).shape == (2, 128)


def test_similarities_are_cosines():
    z = torch.randn(6, 5)
    s = similarities(z)
    assert torch.allclose(s.diagonal(), torch.ones(6), atol=1e-6)
    assert torch.allclose(s[1, 4], torch.nn.functional.cosine_similarity(z[1], z[4], dim=0))


@pytest.mark.parametrize("t", [0.05, 0.2, 1.0])
def test_info_nce_matches_the_formula(t):
    z = torch.randn(10, 7, generator=torch.Generator().manual_seed(1))
    assert info_nce(z, t).item() == pytest.approx(info_nce_by_hand(z, t), rel=1e-5)


@pytest.mark.parametrize("t", [0.05, 0.2, 5.0])
def test_info_nce_is_ln_2n_minus_1_when_all_rows_agree(t):
    z = torch.ones(16, 4)
    assert info_nce(z, t).item() == pytest.approx(math.log(15), rel=1e-6)


def test_info_nce_is_near_zero_when_partners_match_and_others_differ():
    n = 4
    z = torch.eye(8)[:n].repeat(2, 1)  # row i and row i + n are the same unit vector
    assert info_nce(z, 0.05).item() < 1e-6


def test_info_nce_pairs_row_i_with_row_i_plus_n():
    n = 4
    z = torch.eye(8)[:n].repeat(2, 1)
    swapped = torch.cat([z[:n], z[n:].roll(1, dims=0)])
    assert info_nce(swapped, 0.05).item() > 10


def test_positives_only_reaches_its_best_by_collapse():
    z = torch.ones(8, 3)
    assert positives_only(z, 0.2).item() == pytest.approx(-5.0)


def test_train_lowers_the_loss_on_a_small_run():
    """Views that keep their colours: the colour shortcut makes the loss fall within 40 steps."""
    x, _ = textures(256, seed=0)
    f, h = encoder(), head()
    losses = train(f, h, x, steps=40, batch=32, augment=lambda v, g: flip(shift(v, g), g))
    assert sum(losses[-10:]) / 10 < sum(losses[:10]) / 10 - 0.1


def test_find_resolves_step_functions():
    for key in ("data", "augment", "head", "loss", "trainer"):
        assert callable(find(DEFAULT[key]))


def test_codes_are_the_encoder_in_eval_mode():
    x, _ = textures(7, seed=0)
    f = encoder()
    assert torch.allclose(codes(f, x), f(x), atol=1e-6)


def test_probe_standardises_with_the_training_set_only():
    """Shift the test features far away: a probe that uses the training statistics must fail."""
    g = torch.Generator().manual_seed(0)
    y = torch.randint(2, (400,), generator=g)
    x = torch.randn(400, 5, generator=g) + 3 * y[:, None].float()
    assert linear_probe(x[:200], y[:200], x[200:], y[200:]) > 0.95
    assert linear_probe(x[:200], y[:200], x[200:] + 100, y[200:]) < 0.75


def test_probe_scores_one_test_example_with_the_training_statistics():
    """The test set's own mean and spread are never used, so a single test example is fine."""
    g = torch.Generator().manual_seed(0)
    y = torch.randint(2, (200,), generator=g)
    x = torch.randn(200, 5, generator=g) + 3 * y[:, None].float()
    assert linear_probe(x, y, torch.full((1, 5), 3.0), torch.tensor([1])) == 1.0


def test_probe_is_at_chance_on_noise():
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(600, 20, generator=g), torch.randint(4, (600,), generator=g)
    assert linear_probe(x[:300], y[:300], x[300:], y[300:]) < 0.35


def test_coloured_shapes_have_reordered_colours():
    for c in COLOURS:
        assert sorted(c.tolist()) == sorted(COLOURS[0].tolist())
    x, shape, colour = coloured_shapes(50, seed=0)
    assert x.shape == (50, 3, 16, 16) and shape.shape == colour.shape == (50,)


def test_reorder_permutes_channels_and_zoom_keeps_shape():
    x, _, _ = coloured_shapes(20, seed=0)
    g = torch.Generator().manual_seed(0)
    out = reorder(x, g)
    assert torch.allclose(out.sum(1), x.sum(1), atol=1e-6)
    changed = (out != x).flatten(1).any(1).float().mean()
    assert 0.5 < changed < 1.0  # five orders of six move a colour
    assert zoom(x, g).shape == x.shape
