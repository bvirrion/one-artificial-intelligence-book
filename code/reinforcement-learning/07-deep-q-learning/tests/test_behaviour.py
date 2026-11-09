"""The control tasks, the buffer and the chapter's checks, with mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab import rl_control
from lab.rl_control import CartPole, Catch, VecCartPole, advance
from lab.rl_replay import ReplayBuffer

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


HAND = load("s02_by_hand.py", "\n\nprint(")
TRIAD = load("s13_triad.py", '\n\nprint("after')
ENDS = load("s10_collapse.py", '\n\nprint("medians')


def test_by_hand_reaches_the_limit():
    assert HAND["score"](HAND["by_hand"], episodes=3) == (500.0, 500.0)


def test_mutant_force_reversed_fails(monkeypatch):
    monkeypatch.setattr(rl_control, "FORCE", -rl_control.FORCE)
    assert HAND["score"](HAND["by_hand"], episodes=3)[0] < 100


def test_limit_truncates_and_fall_terminates():
    env = CartPole(limit=5)
    s = env.reset(0)
    for _ in range(4):
        s, r, terminated, truncated, _ = env.step(HAND["by_hand"](s))
        assert (r, terminated, truncated) == (1.0, False, False)
    assert env.step(HAND["by_hand"](s))[2:4] == (False, True)
    env = CartPole()
    env.reset(0)
    moves = 0
    while moves < 200:
        moves += 1
        _, _, terminated, truncated, _ = env.step(1)
        if terminated:
            break
    assert terminated and not truncated and moves < 50


def test_vectorised_matches_single():
    vec = VecCartPole(3, seed=0)
    start = vec.reset()
    after, _, _, _, info = vec.step(np.array([0, 1, 1]))
    assert np.allclose(after, advance(start, np.array([-10.0, 10.0, 10.0])))
    vec.state[0, 2] = 1.0
    after, _, terminated, _, info = vec.step(np.array([0, 0, 0]))
    assert terminated[0] and abs(after[0, 2]) <= 0.05 and info["final_obs"][0, 2] > 1.0


def test_catch_lasts_nine_moves_and_pays_one():
    env = Catch()
    for seed in range(5):
        image = env.reset(seed)
        assert image.shape == (10, 5) and image.sum() == 2
        rewards = []
        for _ in range(9):
            image, r, terminated, truncated, _ = env.step(1)
            rewards.append(r)
        assert terminated and not truncated and rewards[:-1] == [0.0] * 8 and rewards[-1] in (1.0, -1.0)


def test_buffer_keeps_the_last_capacity_moves():
    buffer = ReplayBuffer(4, (1,), (), seed=0)
    for i in range(6):
        buffer.add(np.array([i]), i % 2, float(i), np.array([i + 1]), i == 5)
    assert buffer.size == 4 and sorted(buffer.s[:, 0].tolist()) == [2, 3, 4, 5]
    s, a, r, s2, ended = buffer.sample(200)
    assert set(s[:, 0].tolist()) == {2, 3, 4, 5} and a.dtype == np.int64
    assert np.all((s2[:, 0] == s[:, 0] + 1) & (ended == (s[:, 0] == 5)))


def test_mutant_buffer_sampling_past_size_is_caught():
    buffer = ReplayBuffer(100, (1,), (), seed=0)
    for i in range(3):
        buffer.add(np.array([i + 1]), 0, 1.0, np.zeros(1), False)
    buffer.size = buffer.capacity
    s, *_ = buffer.sample(200)
    assert (s[:, 0] == 0).any()


def test_triad_diverges_and_each_removal_settles():
    assert TRIAD["run"](TRIAD["triad"])[-1] > 1e4
    for rule in (TRIAD["no_bootstrap"], TRIAD["on_policy"]):
        assert abs(TRIAD["run"](rule)[-1]) < 1e-3
    assert abs(TRIAD["run"](TRIAD["table"], (1.0, 0.0))[-1][0]) < 1e-3


def test_q_at_endings_reads_only_endings():
    net = torch.nn.Linear(4, 2)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.copy_(torch.tensor([3.0, 7.0]))
    buffer = ReplayBuffer(10, (4,), (), seed=0)
    for i in range(6):
        buffer.add(np.zeros(4), i % 2, 1.0, np.zeros(4), i in (2, 3))
    assert ENDS["q_at_endings"](net, buffer) == pytest.approx(5.0)


def test_broadcast_slip_shape():
    q, y = torch.zeros(8, 1), torch.zeros(8)
    assert (q - y).shape == (8, 8) and (q[:, 0] - y).shape == (8,)
