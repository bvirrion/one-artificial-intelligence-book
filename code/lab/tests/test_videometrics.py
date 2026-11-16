"""lab.videometrics: targets, flow speeds, consistency, the rater and the frozen generator."""
import torch

from lab import videogen
from lab import videometrics as vm


def test_targets_read_the_clip():
    video, tracks = videogen.moving_squares(4, seed=1)
    f, c = vm.frame_targets(video, tracks), vm.clip_targets(video, tracks)
    assert f.shape == (4, 8, 6) and c.shape == (4, 8)
    assert torch.allclose(c[:, 2:4], (tracks[:, -1] - tracks[:, 0]) / 7)
    assert (f[..., 3:] >= -1).all() and (f[..., 3:] <= 1).all()


def test_frozen_has_no_flow_and_full_consistency():
    frozen = vm.generate("frozen", load=None, n=8).float()
    assert (frozen == frozen[:, :1]).all()
    assert vm.flow_speeds(frozen).abs().max() == 0
    assert abs(vm.consistency(vm.FrameEncoder().eval(), frozen) - 1) < 1e-6


def test_flow_sees_the_motion_of_real_clips():
    video, tracks = videogen.moving_squares(16, seed=1)
    true = (tracks[:, 1:] - tracks[:, :-1]).norm(dim=-1).mean()
    assert 0.8 * true < vm.flow_speeds(video).mean() < 1.4 * true


def test_rater_prefers_moving_and_square_clips():
    video, _ = videogen.moving_squares(16, seed=1)
    frozen = video[:, :1].expand_as(video)
    assert vm.moves_well(video).float().mean() > 0.9 and not vm.moves_well(frozen).any()
    assert (vm.rate(video, frozen, "motion") == 1).all()
    assert (vm.rate(video, video, "sharp") == 0.5).all()


def test_encoders_give_d_features():
    video, _ = videogen.moving_squares(3, seed=1)
    assert vm.features(vm.FrameEncoder().eval(), video).shape == (24, vm.D)
    assert vm.features(vm.ClipEncoder().eval(), video).shape == (3, vm.D)
