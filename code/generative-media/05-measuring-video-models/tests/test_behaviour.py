"""What the chapter claims, on small cases with known answers; no trained model is needed."""
import itertools
import math

import lab.videometrics as vm
import torch
from lab import genmetrics, videogen


def test_frechet_is_zero_for_one_set_and_grows_with_a_shift():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(512, 4, generator=g)
    assert abs(genmetrics.fid_from_features(a, a)) < 1e-6
    assert abs(genmetrics.fid_from_features(a, a + 1) - 4) < 1e-4  # the squared shift of the mean


def test_frechet_in_one_dimension_is_mean_and_sd_gaps_squared():
    mu = genmetrics.frechet_distance(torch.zeros(1), torch.eye(1) * 4, torch.ones(1), torch.eye(1))
    assert abs(float(mu) - (1 + (2 - 1) ** 2)) < 1e-6


def test_frozen_clips_have_real_frames_and_no_motion():
    real = vm.generate("real", load=None, n=16).float()
    frozen = vm.generate("frozen", load=None, n=16).float()
    assert torch.equal(frozen[:, 3], real[:, 0])
    assert vm.flow_speeds(frozen).abs().max() == 0 and vm.flow_speeds(real).min() >= 0
    encoder = vm.FrameEncoder().eval()
    assert abs(vm.consistency(encoder, frozen) - 1) < 1e-6 and vm.consistency(encoder, real) < 1


def test_shuffling_frames_leaves_the_per_frame_features_unchanged():
    real = vm.generate("real", load=None, n=8).float()
    shuffled = real[:, torch.randperm(8, generator=torch.Generator().manual_seed(0))]
    encoder = vm.FrameEncoder().eval()
    a, b = vm.features(encoder, real), vm.features(encoder, shuffled)
    assert torch.allclose(a.sort(dim=0).values, b.sort(dim=0).values)


def test_motion_distance_of_still_clips_is_about_the_real_speed():
    real = vm.generate("real", load=None, n=32).float()
    frozen = vm.generate("frozen", load=None, n=32).float()
    d, mean = vm.motion_distance(real, frozen), vm.flow_speeds(real).mean()
    assert abs(d - mean) < 0.1


def test_rater_ties_count_a_half_and_noise_moves_the_win_rate():
    video, _ = videogen.moving_squares(8, seed=1)
    assert float(vm.rate(video, video, "motion").mean()) == 0.5
    q, p = 0.75, 0.3
    assert math.isclose(q * (1 - p) + (1 - q) * p, p + q * (1 - 2 * p))


def test_spearman_steps_by_a_tenth_for_five_items():
    sums = {sum((a - b) ** 2 for a, b in zip(range(5), perm, strict=True))
            for perm in itertools.permutations(range(5))}
    assert all(s % 2 == 0 for s in sums) and 2 in sums
    assert round(6 * 2 / 120, 2) == 0.1
