import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, VecPendulum
from lab.rl_preferences import pairwise_preference_loss, preference_accuracy
from torch import nn

SEGMENT = 25  # steps in a clip shown to the rater: 1.25 s of pendulum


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


obs, true = random_segments(1200, seed=0)
rng = np.random.default_rng(0)
a, b = obs[0::2], obs[1::2]  # 600 pairs: 500 to train on, 100 held out
prefer_a = rater(true[0::2], true[1::2], rng)
torch.manual_seed(0)
net = RewardNet()
loss = fit(net, a[:500], b[:500], prefer_a[:500])
with torch.no_grad():
    held = preference_accuracy(net(a[500:]).sum(1), net(b[500:]).sum(1), torch.as_tensor(prefer_a[500:]))
    corr = np.corrcoef(net(obs).numpy().ravel(), true.ravel())[0, 1]
print(f"500 rated pairs: training loss {loss:.3f}; held-out pairs ordered as the rater did: {held:.1%}")
print(f"r^ against the true reward, per state over all clips: correlation {corr:.3f}")
