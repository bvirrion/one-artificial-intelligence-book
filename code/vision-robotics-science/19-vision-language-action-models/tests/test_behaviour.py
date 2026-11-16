"""The chapter's machinery without a trained model: the bins and the binning error rule, the
scenes, the demonstrator, the held-out split, and the model's shapes and size."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import pushworld  # noqa: E402
import vla  # noqa: E402


@pytest.mark.parametrize("bins", [2, 8, 64, 256])
def test_a_binned_action_is_at_most_the_range_over_the_bins_off(bins):
    a = np.linspace(-1, 1, 10_001)
    back = vla.detokenise(vla.tokenise(a, bins), bins)
    assert np.abs(back - a).max() <= 1 / bins + 1e-12
    assert vla.tokenise([-1.0, 1.0], bins).tolist() == [0, bins - 1]


def test_the_held_out_pairs_are_a_latin_square():
    assert len(vla.SEEN) == 12 and not set(vla.SEEN) & set(vla.HELD_OUT)
    for c in pushworld.COLOURS:
        assert sum(p[0] == c for p in vla.SEEN) == 3
    for d in pushworld.DIRECTIONS:
        assert sum(p[1] == d for p in vla.SEEN) == 3


def test_a_scene_is_fixed_by_its_seed_and_its_blocks_are_apart():
    a, b = pushworld.Scene(7, "red", "left"), pushworld.Scene(7, "red", "left")
    assert np.array_equal(a.blocks, b.blocks) and np.array_equal(a.q, b.q)
    gaps = np.linalg.norm(a.blocks[:, None] - a.blocks[None], axis=-1) + np.eye(4)
    assert gaps.min() > 0.17
    assert a.image().shape == (3, 32, 32) and a.image().dtype == np.uint8
    assert a.state().shape == (2 * 2 + 4,)


def test_a_hand_that_is_up_passes_over_the_blocks():
    scene = pushworld.Scene(3, "blue", "up")
    for _ in range(pushworld.STEPS):
        scene.move(np.array([1.0, 1.0, -1.0]))
        scene.move(np.array([-1.0, -1.0, -1.0]))
    assert np.abs(scene.moved()).max() == 0 and scene.pushed == 0


@pytest.mark.parametrize("pair", [("red", "right"), ("yellow", "up"), ("green", "down")])
def test_the_scripted_demonstrator_pushes_the_named_block(pair):
    wins = [pushworld.demonstrate(seed, *pair)[0].success() for seed in range(5)]
    assert all(wins)


def test_the_three_joint_arm_is_padded_to_the_two_joint_state_layout():
    scene = pushworld.Scene(1, "red", "right", pushworld.ARM3)
    assert vla.padded(scene.state(), 3).shape == (2 * vla.JOINTS + 4,)
    two = pushworld.Scene(1, "red", "right").state()
    padded = vla.padded(two, 2)
    assert padded[2] == 0 and padded[5] == 0 and np.array_equal(padded[6:], two[4:])


def test_the_model_has_25_tokens_three_queries_and_384737_parameters():
    torch.manual_seed(0)
    model = vla.VLA()
    assert sum(p.numel() for p in model.parameters()) == 384_737
    scene = pushworld.Scene(0, "red", "right")
    images = torch.as_tensor(np.stack([scene.image()] * 2))
    states = torch.as_tensor(np.stack([vla.padded(scene.state(), 2)] * 2))
    words = torch.as_tensor([vla.word_ids(pushworld.instruction("red", "right"))] * 2)
    f = model.features(images, states, words, torch.zeros(2, dtype=torch.long))
    assert f.shape == (2, 3, 96)
    actions = model.act(images, states, words, [0, 0], torch.Generator().manual_seed(0))
    assert actions.shape == (2, 3) and np.abs(actions).max() <= 1


def test_film_starts_as_the_identity():
    model = vla.VLA()
    assert torch.count_nonzero(model.film.weight) == 0
    assert torch.count_nonzero(model.film.bias) == 0
