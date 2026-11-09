import numpy as np
import torch
from lab.rl_control import VecCartPole
from lab.rl_ppo import gae
from torch import nn

ENVS, T, GAMMA, STEPS = 16, 16, 0.99, 150000


def rollout(env, obs, actor, rng):
    """T steps of ENVS carts. Returns arrays of shape T x N, and where each episode that ended ended."""
    states, actions, rewards, finals, terminated, ends = [], [], [], [], [], []
    for _ in range(T):
        with torch.no_grad():
            p = torch.softmax(actor(torch.as_tensor(obs, dtype=torch.float32)), dim=1)[:, 1].numpy()
        a = (rng.random(ENVS) < p).astype(int)
        nxt, r, term, trunc, info = env.step(a)
        for x, y in zip((states, actions, rewards, finals, terminated, ends),
                        (obs, a, r, info["final_obs"], term, term | trunc), strict=True):
            x.append(y)
        obs = nxt
    return obs, [np.array(x) for x in (states, actions, rewards, finals, terminated, ends)]


def train(seed, lam, steps=STEPS):
    """The actor and the critic are separate networks with their own learning rates."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = VecCartPole(ENVS, seed)
    actor = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
    critic = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam([{"params": actor.parameters(), "lr": 1e-3}, {"params": critic.parameters(), "lr": 1e-2}])
    obs, length, curve = env.reset(), np.zeros(ENVS, int), []
    for used in range(T * ENVS, steps + 1, T * ENVS):
        obs, (s, a, r, finals, terminated, ends) = rollout(env, obs, actor, rng)
        for t in range(T):  # bookkeeping: the length of every episode that ended
            length += 1
            curve += [(used, n) for n in length[ends[t]]]
            length[ends[t]] = 0
        x = torch.as_tensor(s, dtype=torch.float32)
        dist = torch.distributions.Categorical(logits=actor(x))
        value = critic(x)[..., 0]
        with torch.no_grad():
            next_values = critic(torch.as_tensor(finals, dtype=torch.float32))[..., 0]
            advantage, g = gae(torch.as_tensor(r, dtype=torch.float32), value, next_values,
                               torch.as_tensor(terminated), torch.as_tensor(ends), GAMMA, lam)
        loss = (-(dist.log_prob(torch.as_tensor(a)) * advantage).mean() + 0.5 * ((g - value) ** 2).mean()
                - 0.01 * dist.entropy().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.array(curve)


def scores(curve):
    """Mean episode length in each block of 10,000 moves: averaged over the blocks (the area), and the last."""
    blocks = [curve[(curve[:, 0] > k) & (curve[:, 0] <= k + 10000), 1].mean() for k in range(0, STEPS, 10000)]
    return np.mean(blocks), blocks[-1]


print("A2C with GAE on 16 carts, 16-move windows, 150,000 moves; 5 seeds")
for lam in (0.0, 0.95):
    rows = np.array([scores(train(seed, lam)) for seed in range(5)])
    print(f"lambda {lam:4.2f}  area        " + "  ".join(f"{x:6.1f}" for x in rows[:, 0]))
    print("             last block  " + "  ".join(f"{x:6.1f}" for x in rows[:, 1]))
