"""The chapter's methods, each with the mutant its test must catch. Nothing here trains a DQN or a full MAML run: the
tests use tiny episodes, a few thousand table updates, and one-step meta-gradients."""
import itertools
from pathlib import Path

import numpy as np
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
ONE_GOAL = ("h = np.arange(n) if every_goal else np.array([g])", "h = np.array([g])")
NOT_ABSORBED = ("p, p[0] = q, 0.0", "p = q")
OLD_REWARD = ("states[-1], reward(states[t + 1], states[-1]))", "states[-1], reward(states[t + 1], g))")
ANY_TIME = ("rng.integers(t + 1, len(states), k)", "rng.integers(0, len(states), k)")
NO_NOISE = ("a if rng.random() < 2 / 3 else", "a if rng.random() < 2 else")
PLAIN_GAMMA = ("discount=lambda gamma, k: gamma**k)", "discount=lambda gamma, k: gamma)")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def test_every_goal_update_solves_goals_never_commanded():
    for edits, many in (((), True), ((ONE_GOAL,), False)):
        ns = load("s02_every_goal.py", edits)
        _, first = ns["train"](ns["CORNERS"], 5000, every_goal=True)
        assert ((first >= 0).sum() > 40) == many
        assert (first[ns["CORNERS"]] >= 0).sum() >= (4 if many else 0)


def test_hit_probability_matches_enumeration():
    """At 3 bits, every start, every other goal and every sequence of 3 flips."""
    n, hits, total = 3, 0, 0
    for start, goal in itertools.product(range(8), repeat=2):
        if start == goal:
            continue
        for flips in itertools.product(range(n), repeat=n):
            s, hit = start, False
            for b in flips:
                s ^= 1 << b
                hit |= s == goal
            hits, total = hits + hit, total + 1
    assert np.isclose(load("s04_rare.py")["hit_probability"](3), hits / total)
    assert not np.isclose(load("s04_rare.py", [NOT_ABSORBED])["hit_probability"](3), hits / total)


def episode_states(ns):
    states = [np.array([0, 0, 0, 0]), np.array([1, 0, 0, 0]), np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]),
              np.array([1, 0, 1, 0])]
    return states, [0, 1, 1, 2], np.array([1, 1, 1, 1])


def test_final_relabel_recomputes_the_reward():
    for edits, rewarded in (((), 1), ((OLD_REWARD,), 0)):
        ns = load("s05_hindsight.py", edits)
        replay = ns["Replay"](4, size=100)
        ns["store_final"](replay, *episode_states(ns), np.random.default_rng(0))
        assert replay.count == 8 and int((replay.r[:8] == 0).sum()) == rewarded
        assert (replay.x[4:8, 4:] == [1, 0, 1, 0]).all()  # the relabelled goal is the final state


def test_future_goals_come_from_later_states():
    for edits, later in (((), True), ((ANY_TIME,), False)):
        ns = load("s06_future.py", edits)
        replay, (states, actions, g) = ns["Replay"](4, size=1000), episode_states(ns)
        ns["store_future"](replay, states, actions, g, np.random.default_rng(0), k=50)
        ok = True
        for i in range(replay.count):
            s, goal = replay.x[i, :4], replay.x[i, 4:]
            t = next(j for j in range(4) if (states[j] == s).all() and (states[j + 1] == replay.x2[i, :4]).all())
            ok &= (goal == g).all() or any((goal == x).all() for x in states[t + 1:])
        assert ok == later


def test_options_reach_their_hallway():
    ns = load("s07_rooms.py")
    for _k, h, policy in ns["hallway_options"]():
        for s in policy:
            for _ in range(30):
                s = ns["step"](s, policy[s])
                if s not in policy:
                    break
            assert s == h


def test_noisy_moves():
    for edits, share in (((), 2 / 3), ((NO_NOISE,), 1.0)):
        ns = load("s07_rooms.py", edits)
        rng, start = np.random.default_rng(0), ns["INDEX"][(3, 3)]
        moved = [ns["act"](start, 1, rng) == ns["INDEX"][(3, 4)] for _ in range(9000)]
        assert abs(np.mean(moved) - share) < 0.02


def test_smdp_discount_matches_what_the_policy_earns():
    for edits, honest in (((), True), ((PLAIN_GAMMA,), False)):
        ns = load("s09_discount.py", edits)
        options = ns["hallway_options"]()
        _, Q = ns["smdp_q"](options, episodes=200)
        gap = abs(Q[ns["START"]].max() - ns["greedy_value"](Q, options, episodes=300))
        assert (gap < 0.02) == honest


def meta_loss(ns, theta, x, y, x2, y2, alpha, create_graph=True):
    return ((ns["forward"](ns["adapt"](theta, x, y, alpha, create_graph=create_graph), x2) - y2) ** 2).mean()


def test_maml_gradient_is_second_order():
    """The meta-gradient for the output bias against a central difference; the first-order one misses it."""
    torch.set_default_dtype(torch.float64)
    try:
        ns = load("s10_maml.py")
        theta = [p.detach().double().requires_grad_() for p in ns["init"](0)]
        x, y, more = ns["tasks"](3, 10, np.random.default_rng(0))
        x2, y2 = more(np.random.default_rng(1).uniform(-5, 5, (3, 10, 1)))
        x, y, x2, y2 = x.double(), y.double(), x2.double(), y2.double()
        grads = {}
        for second in (True, False):
            grads[second] = torch.autograd.grad(meta_loss(ns, theta, x, y, x2, y2, 0.1, second), theta)[5].item()
        h, b = 1e-5, theta[5]
        with torch.no_grad():
            b += h
        up = meta_loss(ns, theta, x, y, x2, y2, 0.1).item()
        with torch.no_grad():
            b -= 2 * h
        down = meta_loss(ns, theta, x, y, x2, y2, 0.1).item()
        numeric = (up - down) / (2 * h)
        assert abs(grads[True] - numeric) < 1e-6 * max(1, abs(numeric))
        assert abs(grads[False] - numeric) > 0.05 * abs(numeric)
    finally:
        torch.set_default_dtype(torch.float32)


def test_batched_adaptation_equals_one_task_at_a_time():
    ns = load("s10_maml.py")
    theta = ns["init"](0)
    x, y, _ = ns["tasks"](4, 10, np.random.default_rng(0))
    batched = ns["adapt"](theta, x, y, create_graph=False)
    for i in range(4):
        alone = ns["adapt"](theta, x[i:i + 1], y[i:i + 1], create_graph=False)
        assert all(torch.allclose(a[i], b[0], atol=1e-6) for a, b in zip(batched, alone, strict=True))
