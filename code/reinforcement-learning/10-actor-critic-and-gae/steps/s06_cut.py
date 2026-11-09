import numpy as np
import torch
from lab.rl_control import CartPole, VecCartPole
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


def train(seed, lam, steps=STEPS, cut_is_end=False):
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
        if cut_is_end:
            terminated = ends  # a cut by the time limit treated as a fall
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
    return np.array(curve), actor, critic


def scores(curve):
    """Mean episode length in each block of 10,000 moves: averaged over the blocks (the area), and the last."""
    blocks = [curve[(curve[:, 0] > k) & (curve[:, 0] <= k + 10000), 1].mean() for k in range(0, STEPS, 10000)]
    return np.mean(blocks), blocks[-1]


def values_along(actor, critic, seed=1000):
    """V of every state of one greedy episode, as many moves as it lasts."""
    env, states, over = CartPole(), [], False
    obs = env.reset(seed)
    while not over:
        states.append(obs)
        with torch.no_grad():
            obs, _, terminated, truncated, _ = env.step(int(actor(torch.as_tensor(obs, dtype=torch.float32)).argmax()))
        over = terminated or truncated
    with torch.no_grad():
        return critic(torch.as_tensor(np.array(states), dtype=torch.float32))[:, 0].numpy()


print("lambda 0.95, 5 seeds; the time limit treated as a fall")
rows = np.array([scores(train(seed, 0.95, cut_is_end=True)[0]) for seed in range(5)])
print("area        " + "  ".join(f"{x:6.1f}" for x in rows[:, 0]))
print("last block  " + "  ".join(f"{x:6.1f}" for x in rows[:, 1]))
print("V along one greedy episode, seed 0; a cart that never falls is worth 1 / (1 - 0.99) = 100")
print(f"{'move':26s}" + "".join(f"{t:7d}" for t in (0, 100, 200, 300, 400, 450, 490, 499)))
for name, cut in (("right", False), ("cut as a fall", True)):
    v = values_along(*train(0, 0.95, cut_is_end=cut)[1:])
    print(f"{name:14s} {len(v):3d} moves: " + "".join(f"{v[t]:7.1f}" if t < len(v) else "      -"
                                                      for t in (0, 100, 200, 300, 400, 450, 490, 499)))
