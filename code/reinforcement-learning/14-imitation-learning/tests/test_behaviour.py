"""The road, the expert, recording, the two-state model, DAgger's labels, noise injection and the two-mode head,
with the mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def test_the_expert_stays_near_the_centre():
    ns = load("s01_track.py")
    for seed in range(5):
        total, states, off = ns["drive"](ns["expert"], seed)
        assert total == 600 and not off and np.abs(states[:, 0]).max() < 0.025


def test_leaving_the_road_ends_the_episode_and_the_limit_truncates():
    ns = load("s01_track.py")
    env = ns["Track"](length=5)
    env.reset(0)
    for _ in range(5):
        _, reward, off, truncated, _ = env.step(ns["expert"](env.obs()))
    assert truncated and not off and reward == 1.0
    env.reset(0)
    env.offset, env.heading = 0.99, 0.5
    _, reward, off, _, _ = env.step(1.0)
    assert off and reward == 0.0


def test_record_labels_every_state_with_the_expert():
    ns = load("s02_record.py")
    states, actions = ns["record"](ns["expert"], range(2))
    assert len(states) == 1200 and np.allclose(actions, [ns["expert"](s) for s in states])


def test_the_two_state_model_is_exact():
    ns = load("s07_quadratic.py")
    eps = ns["EPS"]
    for t in (10, 100, 1000):
        assert ns["exact_cost"](eps, t) == pytest.approx(eps * t)
        assert ns["exact_cost"](1.0, t) == pytest.approx(t - (1 - eps) * (1 - (1 - eps) ** t) / eps)


def test_mutant_cloning_that_comes_back_is_not_quadratic():
    ns = load("s07_quadratic.py")
    assert ns["exact_cost"](1.0, 100) > 30 * ns["exact_cost"](ns["EPS"], 100)


def dagger_data(edits=()):
    ns = load("s08_dagger.py", [("yield i + 1, len(states), learner", "yield i + 1, (states, actions), learner"),
                                *edits])
    states, actions = ns["record"](ns["expert"], range(2))
    ns["Clone"].__init__.__defaults__ = (0, 2)  # two epochs: the test is about the labels, not the fit
    _, (all_states, all_actions), _ = next(ns["dagger"](states, actions, iterations=1, laps=1))
    return ns, states, all_states, all_actions


def test_dagger_labels_the_learners_states_with_the_expert():
    ns, states, all_states, all_actions = dagger_data()
    new = all_states[len(states):]
    assert len(new) > 0 and np.allclose(all_actions, [ns["expert"](s) for s in all_states])


def test_mutant_dagger_storing_the_learners_own_actions():
    own = [("new_states, new_actions = record(learner, roads)",
            "new_states = record(learner, roads)[0]\n        new_actions = learner.predict(new_states)")]
    ns, states, all_states, all_actions = dagger_data(own)
    assert not np.allclose(all_actions, [ns["expert"](s) for s in all_states])


def test_noise_moves_the_car_but_not_the_label():
    ns = load("s09_noise.py")
    calm = ns["drive"](ns["noisy_expert"](0.0, 0), 0)[1]
    noisy = ns["drive"](ns["noisy_expert"](0.2, 0), 0)[1]
    assert np.abs(noisy[:, 0]).max() > 3 * np.abs(calm[:, 0]).max()
    assert ns["noisy_expert"](0.0, 0)(noisy[10]) == ns["expert"](noisy[10])


def test_the_rock_ends_a_drive_that_goes_straight_and_the_expert_passes_it():
    ns = load("s10_rock.py")
    _, states, off = ns["drive"](lambda obs: ns["expert"](obs, 0.0), 0)
    assert off and len(states) == ns["ROCK"] - 9
    for side in (-1.0, 1.0):
        _, states, off = ns["drive"](lambda obs, side=side: ns["expert"](obs, side), 0)
        assert not off and np.sign(states[ns["ROCK"], 0]) == side


def test_the_mixture_keeps_two_answers_that_the_mean_averages():
    ns = load("s11_modes.py")
    rng = np.random.default_rng(0)
    states = rng.normal(size=(2000, 4))
    actions = rng.choice([-0.5, 0.5], 2000)
    mean, mixture = ns["Clone"](states, actions, epochs=10), ns["Mixture"](states, actions, epochs=30)
    assert np.abs(mean.predict(states[:200])).mean() < 0.15
    assert np.abs(np.abs(mixture.predict(states[:200])) - 0.5).mean() < 0.1
    with torch.no_grad():
        out = mixture.net(mixture.inputs(states[:200]))
    assert torch.sort(out[:, 2:], 1).values.mean(0).tolist() == pytest.approx([-0.5, 0.5], abs=0.1)
