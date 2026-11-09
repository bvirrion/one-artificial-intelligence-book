"""The chapter's methods, each with the mutant its test must catch. Deep Sea runs 100 seeds in well under a second at
the sizes used here; the maze tests step the environment and the bonuses without training PPO."""
from pathlib import Path

import numpy as np
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"
REWARD_ANYWHERE = ("np.where((col == N) & (first == cap)", "np.where((col >= N - 1) & (first == cap)")
NO_CREDIT = ("start = beta * (N - rows) if optimism is None", "start = 0 * rows if optimism is None")
NO_DOOR = ("~((new[:, 1] > 0.85) & (new[:, 1] < 0.95))", "~((new[:, 1] > 1.85) & (new[:, 1] < 1.95))")
NO_SQRT = ("self.beta / self.counts[key] ** 0.5", "self.beta")
SAME_NETS = ("self.target, self.predictor = mlp(dim, 16), mlp(dim, 16)",
             "self.target = mlp(dim, 16)\n            self.predictor = mlp(dim, 16)\n"
             "            self.predictor.load_state_dict(self.target.state_dict())")


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def test_only_the_all_right_path_pays():
    for edits, paid in (((), False), ((REWARD_ANYWHERE,), True)):
        ns = load("s04_scale.py", edits)
        right_but_first = lambda row, col, rng: np.full(100, int(row > 0))  # noqa: E731, ends in column 5
        assert (ns["deep_sea"](6, right_but_first, cap=3) == 1).all() == paid
        all_right = lambda row, col, rng: np.ones(100, int)  # noqa: E731
        assert (ns["deep_sea"](6, all_right, cap=3) == 1).all()


def test_random_play_matches_two_to_the_n():
    ns = load("s04_scale.py")
    first = ns["deep_sea"](6, *ns["random_agent"](6, 2000), seeds=2000)
    assert abs(first.mean() - ns["expected_episodes"](6)) < 4 * 64 / 2000**0.5
    assert ns["expected_episodes"](3, 0.1) == 8000


def test_count_bonus_is_fast_and_its_mutant_is_not():
    ns = load("s04_scale.py")
    assert ns["deep_sea"](10, *ns["count_agent"](10)).max() < 300
    bad = load("s04_scale.py", [NO_CREDIT])
    assert (bad["deep_sea"](5, *bad["count_agent"](5), cap=1000) == 1000).sum() > 50


def test_maze_wall_and_door():
    for edits, through in (((), True), ((NO_DOOR,), False)):
        maze = load("s05_maze.py", edits)["Maze"](2, 0)
        maze.pos = np.array([[0.4, 0.5], [0.4, 0.9]])
        maze.step(np.array([1, 1]))
        assert maze.pos[0, 0] == 0.4 and (maze.pos[1, 0] > 0.45) == through
    maze = load("s05_maze.py")["Maze"](1, 0)
    maze.pos = np.array([[0.9, 0.0]])
    r, goal, done, _ = maze.step(np.array([1]))
    assert r[0] == 1 and goal[0] and done[0] and np.allclose(maze.pos, [[0.1, 0.1]])


def test_hash_bonus_falls_with_visits_and_its_mutant_does_not():
    for edits, falls in (((), True), ((NO_SQRT,), False)):
        bonus = load("s06_hash.py", edits)["HashCount"](121)
        obs = torch.rand(1, 1, 121)
        values = [bonus(None, None, obs)[0, 0].item() for _ in range(4)]
        assert (abs(values[3] - 0.05) < 1e-6) == falls and abs(values[0] - 0.1) < 1e-6


def test_rnd_marks_novelty_and_a_copied_predictor_does_not():
    for edits, novel in (((), True), ((SAME_NETS,), False)):
        ns = load("s07_rnd.py", edits)
        cells = torch.tensor(ns["Maze"](1, 0).observe(ns["CENTRES"]), dtype=torch.float32)
        left, right = cells[ns["CENTRES"][:, 0] < 0.45], cells[ns["CENTRES"][:, 0] > 0.45]
        rnd = ns["RND"](121)
        for _ in range(200):
            loss = rnd.error(None, None, left).mean()
            rnd.optimiser.zero_grad()
            loss.backward()
            rnd.optimiser.step()
        with torch.no_grad():
            a, b = rnd.error(None, None, left).mean().item(), rnd.error(None, None, right).mean().item()
        assert (b > 10 * a) == novel and (b > 0) == novel


def test_tv_noise_is_in_the_corner_only():
    ns = load("s07_rnd.py")
    maze = ns["Maze"](2, 0, tv=True)
    obs = maze.observe(np.array([[0.1, 0.9], [0.9, 0.1]]))
    assert obs.shape == (2, 129) and (obs[0, 121:] > 0).all() and (obs[1, 121:] == 0).all()
