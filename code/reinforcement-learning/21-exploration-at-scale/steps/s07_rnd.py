import json
import sys
from pathlib import Path

import numpy as np
import torch
from lab.rl_ppo import PPOConfig, gae, ppo_update
from lab.runcache import cached_run, fingerprint
from torch import nn

MOVES = np.array([[0, 0.1], [0.1, 0], [0, -0.1], [-0.1, 0]])  # up, right, down, left
CENTRES = np.stack(np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11), indexing="ij"), -1).reshape(-1, 2)


class Maze:
    """n copies of two rooms in the unit square, a wall between x = 0.4 and x = 0.5 with a door at y = 0.9. Start
    (0.1, 0.1); reward 1, and the end, at x > 0.9 and y < 0.1, the far corner of the right room; at most 100 steps.
    The agent sees a blurred 11 x 11 image of where it is. With tv, 8 more numbers, random in the corner x < 0.2,
    y > 0.8."""

    def __init__(self, n, seed, tv=False, limit=100):
        self.n, self.rng, self.tv, self.limit = n, np.random.default_rng(seed), tv, limit
        self.pos, self.t = np.tile([0.1, 0.1], (n, 1)), np.zeros(n, int)

    def observe(self, pos):
        image = np.exp(-((pos[:, None] - CENTRES[None]) ** 2).sum(-1) / (2 * 0.07**2))
        if not self.tv:
            return image
        on = (pos[:, 0] < 0.2) & (pos[:, 1] > 0.8)
        return np.c_[image, self.rng.random((self.n, 8)) * on[:, None]]

    def step(self, a):
        """Returns the reward, whether the goal was reached, whether the episode ended, and the observation of the
        state reached (before a finished copy restarts)."""
        new = np.clip(self.pos + MOVES[a], 0, 1)
        blocked = ((self.pos[:, 0] < 0.5) != (new[:, 0] < 0.5)) & ~((new[:, 1] > 0.85) & (new[:, 1] < 0.95))
        new[blocked] = self.pos[blocked]
        self.pos, self.t = new, self.t + 1
        goal = (new[:, 0] > 0.9) & (new[:, 1] < 0.1)
        done, reached = goal | (self.t >= self.limit), self.observe(new)
        self.pos[done], self.t[done] = [0.1, 0.1], 0
        return goal.astype(np.float32), goal, done, reached


def mlp(inputs, outputs, hidden=64):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, outputs))


def explore(seed, bonus=None, tv=False, steps=60_000, envs=16, horizon=128):
    """PPO on the maze, the reward plus bonus(obs, actions, next_obs) if given. Returns the steps at the first goal,
    the goals per batch, and the visits to each of the 11 x 11 cells."""
    torch.manual_seed(seed)
    env = Maze(envs, seed, tv)
    obs = env.observe(env.pos)
    policy, value = mlp(obs.shape[1], 4), mlp(obs.shape[1], 1)
    optimiser = torch.optim.Adam([*policy.parameters(), *value.parameters()], lr=3e-4)
    visits, goals, first = np.zeros((11, 11), int), [], None
    for batch in range(steps // (envs * horizon)):
        rows = []
        for _ in range(horizon):
            o = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=policy(o))
                a = dist.sample()
            r, goal, done, reached = env.step(a.numpy())
            np.add.at(visits.reshape(-1), reached[:, :121].argmax(1), 1)
            if first is None and goal.any():
                first = (batch * horizon + len(rows) + 1) * envs
            rows.append((o, a, dist.log_prob(a), torch.tensor(r), torch.tensor(goal), torch.tensor(done),
                         torch.tensor(reached, dtype=torch.float32)))
            obs = env.observe(env.pos)
        o, a, logp, r, goal, done, reached = (torch.stack(x) for x in zip(*rows, strict=True))
        goals.append(int(goal.sum()))
        intrinsic = bonus(o, a, reached) if bonus else torch.zeros_like(r)
        with torch.no_grad():
            values, next_values = value(o).squeeze(-1), value(reached).squeeze(-1)
        advantages, returns = gae(r + intrinsic, values, next_values, goal, done)
        data = {"obs": o.flatten(0, 1), "actions": a.flatten(), "logp": logp.flatten(), "values": values.flatten(),
                "advantages": advantages.flatten(), "returns": returns.flatten()}
        ppo_update(lambda x: torch.distributions.Categorical(logits=policy(x)), lambda x: value(x).squeeze(-1), data,
                   optimiser, PPOConfig())
    return {"first": first, "goals": goals, "visits": visits.tolist()}


class HashCount:
    """A count bonus over hashed observations: 16 signs of fixed random projections name a bucket, and a visit to a
    bucket seen n times so far, this one included, pays beta / sqrt(n)."""

    def __init__(self, dim, beta=0.1, bits=16, seed=0):
        self.projection = torch.randn(dim, bits, generator=torch.Generator().manual_seed(seed))
        self.powers, self.beta, self.counts = 2 ** torch.arange(bits), beta, {}

    def __call__(self, obs, actions, reached):
        keys = (((reached @ self.projection) > 0).long() * self.powers).sum(-1)
        bonus = torch.zeros(keys.shape)
        for index, key in np.ndenumerate(keys.numpy()):
            self.counts[key] = self.counts.get(key, 0) + 1
            bonus[index] = self.beta / self.counts[key] ** 0.5
        return bonus


class PredictionBonus:
    """A bonus from a prediction error: each batch, the error on every transition, divided by a running estimate of
    its standard deviation, times beta; then a few gradient steps on the predictor."""

    def __init__(self, beta=0.1, steps=4):
        self.beta, self.steps, self.scale = beta, steps, None

    def __call__(self, obs, actions, reached):
        error = self.error(obs.flatten(0, 1), actions.flatten(), reached.flatten(0, 1))
        for _ in range(self.steps):
            loss = self.error(obs.flatten(0, 1), actions.flatten(), reached.flatten(0, 1)).mean()
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
        std = error.std().item()
        self.scale = std if self.scale is None else 0.99 * self.scale + 0.01 * std
        return (self.beta * error / self.scale).detach().reshape(actions.shape)


class RND(PredictionBonus):
    """Random network distillation: a fixed random network of the reached observation, and a predictor of it."""

    def __init__(self, dim, seed=0, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.target, self.predictor = mlp(dim, 16), mlp(dim, 16)
        self.target.requires_grad_(False)
        self.optimiser = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)

    def error(self, obs, actions, reached):
        return ((self.predictor(reached) - self.target(reached)) ** 2).mean(-1)


class Curiosity(PredictionBonus):
    """Forward-model curiosity: predict the reached observation from the observation and the action."""

    def __init__(self, dim, seed=0, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.model = mlp(dim + 4, dim)
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def error(self, obs, actions, reached):
        guess = self.model(torch.cat([obs, nn.functional.one_hot(actions, 4).float()], -1))
        return ((guess - reached) ** 2).mean(-1)


BONUSES = {"count": lambda tv: HashCount(129 if tv else 121), "rnd": lambda tv: RND(129 if tv else 121),
           "curiosity": lambda tv: Curiosity(129 if tv else 121)}

# The training runs: one seed of explore() is about 40 s, run once by runs/train.py and kept in the cache.
# The run sees this file's text above this line only.
HERE = Path(__file__).resolve().parents[1]
RUN, ABOVE = HERE / "runs" / "train.py", Path(__file__).read_text().split("\n# The training runs")[0]


def trained(seed, method="none", tv=False):
    """explore(seed) with the named bonus, from the cache."""
    stem = "rl21-" + fingerprint(ABOVE, RUN, HERE.parents[1] / "lab" / "rl_ppo.py", seed, method, tv)
    cache = cached_run(stem, [sys.executable, str(RUN), __file__, stem, str(seed), method, str(tv)], (".json",))
    return json.loads((cache / f"{stem}.json").read_text())


def report(name, runs):
    for seed, run in enumerate(runs):
        visits = np.array(run["visits"])
        print(f"{name}, seed {seed}: first goal at step {run['first']}; goals in the last 10 batches "
              f"{sum(run['goals'][-10:])}; cells visited {(visits > 0).sum()} of 121")


cells = Maze(1, 0).observe(CENTRES)  # the image of each of the 121 cells
left = torch.tensor(cells[CENTRES[:, 0] < 0.45], dtype=torch.float32)
right = torch.tensor(cells[CENTRES[:, 0] > 0.45], dtype=torch.float32)
for name, copy in (("RND", False), ("RND, predictor a copy of the target", True)):
    rnd = RND(121)
    if copy:
        rnd.predictor.load_state_dict(rnd.target.state_dict())
    for _ in range(300):  # train on the left room only
        loss = rnd.error(None, None, left).mean()
        rnd.optimiser.zero_grad()
        loss.backward()
        rnd.optimiser.step()
    with torch.no_grad():
        print(f"{name}: error on the left room, trained on, {rnd.error(None, None, left).mean():.2e}; on the right "
              f"room, never seen, {rnd.error(None, None, right).mean():.2e}")
report("RND", [trained(seed, "rnd") for seed in range(3)])
report("curiosity", [trained(seed, "curiosity") for seed in range(3)])
