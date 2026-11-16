"""The chapter's machinery without a trained policy: the demonstrator succeeds both ways,
chunk targets stop at the episode's end, the spatial softmax finds a bright spot, the
ensemble averages with ACT's weights, sign changes are counted, and clipped DDIM stays in
range."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import rollout  # noqa: E402
from policies import Encoder, Policy, chunks  # noqa: E402
from pushtask import SPEED, STEPS, TARGET, Task, demonstrate  # noqa: E402


def test_the_demonstrator_goes_both_ways_and_ends_on_the_mark():
    for seed, side in ((1000, 1), (1001, -1)):
        task, images, states, actions = demonstrate(seed, side)
        assert task.success() and not task.hit
        assert abs(task.scene.block_x - TARGET) < 0.03
        assert images.shape == (STEPS, 3, 64, 64) and images.dtype == np.uint8
        assert np.sign(actions[0, 1]) == side and np.linalg.norm(actions, axis=1).max() <= SPEED + 1e-6


def test_a_hit_is_never_a_success():
    task = Task(1000)
    task.scene.block_x = TARGET
    task.hit = True
    assert not task.success()


def test_chunk_targets_repeat_the_last_action_of_the_episode():
    actions = np.arange(10, dtype=np.float32)[:, None].repeat(2, 1)
    episodes = np.array([0] * 5 + [1] * 5)
    out = chunks(actions, episodes, 3)
    assert out[0, :, 0].tolist() == [0, 1, 2]
    assert out[3, :, 0].tolist() == [3, 4, 4] and out[4, :, 0].tolist() == [4, 4, 4]
    assert out[5, :, 0].tolist() == [5, 6, 7]


def test_spatial_softmax_finds_a_bright_spot():
    enc = Encoder()
    with torch.no_grad():
        for layer in enc.conv:
            if isinstance(layer, torch.nn.Conv2d):
                layer.weight.zero_()
                layer.bias.zero_()
                c = layer.weight.shape[2] // 2
                for o in range(layer.weight.shape[0]):
                    layer.weight[o, 0, c, c] = 50.0     # pass channel 0 through, sharply
        image = torch.zeros(1, 3, 64, 64, dtype=torch.uint8)
        image[0, 0, 48:52, 12:16] = 255                  # a spot left of centre, low down
        h = enc.conv(image.float() / 255).flatten(2).softmax(-1)
        x, y = float(h[0, 0] @ enc.gx), float(h[0, 0] @ enc.gy)
    assert x < -0.4 and y > 0.4                          # image rows grow downwards


def test_the_ensemble_uses_acts_weights():
    class Counter:
        horizon = 8

        def __init__(self):
            self.k = 0

        def chunk(self, images, states, generator, steps=None):
            self.k += 1                                  # the k-th query predicts k everywhere
            return np.full((len(images), 8, 2), 0.01 * self.k)

    run = rollout.evaluate(Counter(), [1000], ensemble=True)
    w = np.exp(-0.1 * np.arange(8))
    expected = 0.01 * (w @ np.arange(14, 22)) / w.sum()   # at decision 20: queries 14 to 21 live
    assert abs(run.actions[0, 20, 0] - expected) < 1e-9
    plain = rollout.evaluate(Counter(), [1000], execute=4)
    assert abs(plain.actions[0, 5, 0] - 0.02) < 1e-12     # the second query, made at decision 4


def test_switches_counts_sign_changes_above_the_threshold():
    a = np.zeros((1, 6, 2))
    a[0, :, 1] = [0.3, 0.02, -0.3, -0.01, 0.4, 0.2]
    assert rollout.switches(a).tolist() == [2]


def test_clipped_ddim_stays_within_the_clip():
    torch.manual_seed(0)
    policy = Policy("diffusion", horizon=2).eval()
    images = np.zeros((3, 3, 64, 64), np.uint8)
    states = np.zeros((3, 4), np.float32)
    out = rollout.Clipped(policy, 5).chunk(images, states, torch.Generator().manual_seed(0))
    assert out.shape == (3, 2, 2) and np.abs(out).max() <= 1.5 * SPEED + 1e-6
