"""What the chapter claims, on small cases with known answers; no trained model is needed."""
import contextlib
import importlib.util
import io
from pathlib import Path

import torch
from lab import videogen

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_reshape_round_trip():
    m = load("s03_time_axis")
    assert m.same and torch.equal(m.back, m.h)


def test_zero_initialised_temporal_block_is_the_identity():
    h = torch.randn(16, 5, 32)
    assert torch.equal(videogen.TemporalBlock(32, 4)(h, 8), h)
    maps = torch.randn(16, 32, 3, 3)
    assert torch.equal(videogen.TemporalBlock(32, 4)(maps, 8), maps)


def test_without_position_attention_across_frames_is_permutation_equivariant():
    torch.manual_seed(1)
    B, F, N, d = 2, 6, 4, 16
    h, perm = torch.randn(B * F, N, d), torch.randperm(F)

    def shuffle(x):
        return x.view(B, F, N, d)[:, perm].reshape(B * F, N, d)

    blind = videogen.TemporalBlock(d, 4, position=False, zero_init=False)
    seeing = videogen.TemporalBlock(d, 4, position=True, zero_init=False)
    assert torch.allclose(blind(shuffle(h), F), shuffle(blind(h, F)), atol=1e-5)
    assert not torch.allclose(seeing(shuffle(h), F), shuffle(seeing(h, F)), atol=1e-3)


def test_inflated_model_equals_the_image_model_at_zero_init():
    image = videogen.frame_model(seed=3)
    with torch.no_grad():  # a nonzero output layer, so the comparison means something
        image.out.weight.normal_(0, 0.1)
    x, t = torch.randn(2, 4, 3, 16, 16), torch.rand(2)
    alone = image(x.flatten(0, 1), t.repeat_interleave(4)).view(x.shape)
    assert torch.equal(videogen.FactorisedDenoiser(image)(x, t), alone)
    assert not torch.allclose(videogen.FactorisedDenoiser(image, zero_init=False)(x, t), alone)


def test_moving_squares_stay_inside_and_pass_the_clip_test():
    video, tracks = videogen.moving_squares(64, seed=5)
    assert video.shape == (64, 8, 3, 16, 16) and video.min() == -1 and video.max() > 0.8
    assert videogen.square_frames(video).all()
    assert tracks.min() > 2.5 and tracks.max() < 13.5
    assert videogen.track_error(video).max() < 0.5
    shuffled = video[:, torch.tensor([3, 0, 6, 1, 7, 2, 5, 4])]
    assert videogen.track_error(shuffled).median() > 1.0


def test_track_error_is_zero_on_a_straight_constant_path():
    frames = torch.full((1, 6, 3, 16, 16), -1.0)
    for f in range(6):
        frames[0, f, :, 5:8, 2 + f:5 + f] = 1.0
    assert videogen.track_error(frames).item() < 1e-5


def test_factorised_cost_ratio_is_fn_over_f_plus_n():
    for F, N in ((8, 64), (64, 1024), (16, 16)):
        joint, fact = (F * N) ** 2, F * N ** 2 + N * F ** 2
        assert abs(joint / fact - F * N / (F + N)) < 1e-9
