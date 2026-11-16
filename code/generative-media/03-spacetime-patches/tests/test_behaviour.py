"""What the chapter claims, on small cases with known answers; no trained model is needed."""
import contextlib
import importlib.util
import io
from pathlib import Path

import pytest
import torch
from lab import spacetime

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("t,p", [(1, 4), (2, 4), (4, 8), (2, 2)])
def test_tubelets_round_trip_and_count(t, p):
    x = torch.randn(2, 8, 3, 16, 16)
    tokens = spacetime.tubelets(x, t, p)
    assert tokens.shape == (2, (8 // t) * (16 // p) ** 2, 3 * t * p * p)
    assert torch.equal(spacetime.untubelets(tokens, t, p, (8, 3, 16, 16)), x)


def test_first_tubelet_is_the_top_left_block_of_the_first_frames():
    x = torch.randn(1, 4, 3, 8, 8)
    first = spacetime.tubelets(x, 2, 4)[0, 0].view(3, 2, 4, 4)  # C, t, p, p
    assert torch.equal(first, x[0, :2, :, :4, :4].transpose(0, 1))


def test_tubelet_embedding_is_a_linear_map_of_tubelets():
    m = load("s02_embed")
    assert torch.allclose(m.a, m.b, atol=1e-5)


def test_joint_and_factorised_have_the_same_parameters_and_start_at_zero():
    joint = spacetime.SpacetimeDenoiser(attention="joint")
    fact = spacetime.SpacetimeDenoiser(attention="factorised")
    count = [sum(p.numel() for p in m.parameters()) for m in (joint, fact)]
    assert count[0] == count[1]
    x = torch.randn(2, 8, 3, 16, 16)
    assert torch.equal(joint(x, torch.rand(2)), torch.zeros_like(x))


def test_one_spatial_block_keeps_time_steps_apart():
    model = spacetime.SpacetimeDenoiser(attention="factorised", layers=1)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
        x, t = torch.randn(1, 8, 3, 16, 16), torch.full((1,), 0.5)
        y = x.clone()
        y[:, :2] += 1.0  # change the first time step of tubelets only
        a, b = model(x, t), model(y, t)
    assert (a[:, 2:] - b[:, 2:]).abs().max() < 1e-5
    assert (a[:, :2] - b[:, :2]).abs().max() > 1e-2


@pytest.mark.parametrize("halvings", [1, 2, 3])
def test_video_vae_shapes(halvings):
    vae = spacetime.VideoVAE(time_halvings=halvings)
    x = torch.randn(2, 8, 3, 16, 16)
    mean, logvar = vae.encode(x)
    assert mean.shape == (2, *vae.latent_shape((8, 3, 16, 16))) == (2, 8 >> halvings, 4, 4, 4)
    assert vae.decode(mean).shape == x.shape


def test_pack_mask_is_block_diagonal():
    sets = [torch.randn(n, 4) for n in (3, 1, 2)]
    packed, mask = spacetime.pack(sets)
    assert packed.shape == (1, 6, 4) and int(mask.sum()) == 9 + 1 + 4
    assert mask[0, 2] and not mask[2, 3] and mask[4, 5]


def test_masked_packing_equals_each_clip_alone_and_unmasked_does_not():
    m = load("s10_packing")
    layer, sets = m.layer, m.sets
    packed, mask = spacetime.pack(sets)
    with torch.no_grad():
        masked = layer(packed, mask)[0].split([len(s) for s in sets])
        open_ = layer(packed)[0].split([len(s) for s in sets])
        for i, s in enumerate(sets):
            alone = layer(s[None])[0]
            assert torch.allclose(masked[i], alone, atol=1e-5)
            assert not torch.allclose(open_[i], alone, atol=1e-2)


def test_token_counts_of_real_clips():
    m = load("s12_scale_down")
    assert m.tokens(60, 24, 720, 1280, 4, 8, 2) == 360 * 45 * 80 == 1_296_000
    assert m.tokens(8, 1, 16, 16, 2, 1, 2) == 256 and m.tokens(8, 1, 16, 16, 2, 4, 1) == 64
    assert m.tokens(5, 24, 256, 256, 4, 8, 2) == 30 * 16 * 16
