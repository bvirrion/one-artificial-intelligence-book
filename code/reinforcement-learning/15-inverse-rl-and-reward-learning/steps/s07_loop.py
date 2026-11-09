import json
import sys
from pathlib import Path

import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, VecPendulum
from lab.rl_preferences import pairwise_preference_loss, preference_accuracy, train_pendulum
from lab.runcache import cached_run, fingerprint
from torch import nn

SEGMENT = 25  # steps in a clip shown to the rater: 1.25 s of pendulum
FIRST, LABELS, UNTIL = 200, 20, 40  # pairs rated before training; then per rollout, for the first 40 of 50


def random_segments(n, seed):
    """n clips of the pendulum under random torques: observations (n, SEGMENT, 3) and true rewards (n, SEGMENT)."""
    env, rng = VecPendulum(n, seed), np.random.default_rng(seed)
    obs, xs, rs = env.reset(), [], []
    for _ in range(SEGMENT):
        xs.append(obs)
        obs, r, *_ = env.step(MAX_TORQUE * rng.uniform(-1, 1, n))
        rs.append(r)
    return np.stack(xs, 1), np.stack(rs, 1)


def rater(true_a, true_b, rng, error=0.0):
    """A synthetic rater: prefers the clip with the larger true return; with probability error, answers at random."""
    prefer_a = (true_a.sum(1) > true_b.sum(1)).astype(float)
    guess = rng.random(len(prefer_a)) < error
    prefer_a[guess] = rng.random(guess.sum()) < 0.5
    return prefer_a


class RewardNet(nn.Module):
    """r^(s): two hidden layers of 64, from the observation (cos, sin, speed) to one number."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs):
        return self.net(torch.as_tensor(obs, dtype=torch.float32))[..., 0]


def fit(net, obs_a, obs_b, prefer_a, epochs=200, seed=0):
    """Full-batch Adam on the preference loss: each clip's score is the sum of r^ over its states."""
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    prefer_a = torch.as_tensor(prefer_a, dtype=torch.float32)
    for _ in range(epochs):
        loss = pairwise_preference_loss(net(obs_a).sum(1), net(obs_b).sum(1), prefer_a)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return loss.item()


def clips(obs, rewards):
    """Cut a rollout of T x 8 episodes into clips of SEGMENT steps: (n, SEGMENT, 3) and (n, SEGMENT)."""
    return obs.transpose(1, 0, 2).reshape(-1, SEGMENT, 3), rewards.T.reshape(-1, SEGMENT)


def run(seed, online=True, error=0.0):
    """PPO on the pendulum, trained on r^ normalised per batch, while r^ learns from a rater's preferences:
    FIRST pairs of random clips before training, then LABELS pairs of clips of the agent's own play per rollout."""
    rng, net = np.random.default_rng(seed), RewardNet()
    obs, true = random_segments(2 * FIRST, seed)
    pairs = [obs[0::2], obs[1::2], rater(true[0::2], true[1::2], rng, error)]
    fit(net, *pairs, seed=seed)
    trace = []

    def on_rollout(i, raw, rewards):
        if not online or i >= UNTIL:
            return
        o, r = clips(raw, rewards)
        a, b = np.split(rng.permutation(len(o))[: 2 * LABELS], 2)
        label = rater(r[a], r[b], rng, error)
        with torch.no_grad():  # how well r^ ranks the new pairs before it learns from them
            trace.append(preference_accuracy(net(o[a]).sum(1), net(o[b]).sum(1), torch.as_tensor(label)))
        for k, new in enumerate((o[a], o[b], label)):
            pairs[k] = np.concatenate([pairs[k], new])
        fit(net, *pairs, epochs=20, seed=seed + i + 1)

    def reward_fn(raw, actions):
        with torch.no_grad():
            r = net(raw).numpy()
        return (r - r.mean()) / (r.std() + 1e-8)

    dashboard = train_pendulum(seed, reward_fn=reward_fn, on_rollout=on_rollout)[2]
    return {"seed": seed, "labels": len(pairs[2]), "returns": [row["return"] for row in dashboard], "accuracy": trace}


# The cached runs: three seeds of about 85 s each, run once by runs/loop.py and kept in the cache.
HERE = Path(__file__).resolve().parents[1]
RUN, LAB = HERE / "runs" / "loop.py", HERE.parents[1] / "lab"
ABOVE = Path(__file__).read_text().split("\n# The cached runs")[0]


def loop_runs(**options):
    """run(seed, **options) for seeds 0, 1 and 2, from the cache."""
    key = json.dumps(options, sort_keys=True)
    stem = "rl15-" + fingerprint(ABOVE, RUN, LAB / "rl_preferences.py", LAB / "rl_ppo.py", LAB / "rl_control.py", key)
    cache = cached_run(stem, [sys.executable, str(RUN), __file__, stem, key], (".json",))
    return json.loads((cache / f"{stem}.json").read_text())


print("PPO on r^, 3 seeds: the true return of the mean action every 16,000 steps")
for name, options in (("online, 1,000 labels", {}), ("random clips only, 200", {"online": False})):
    for r in loop_runs(**options):
        print(f"  {name:22s} seed {r['seed']}: " + " ".join(f"{x:7.1f}" for x in r["returns"])
              + f"; labels {r['labels']}")
