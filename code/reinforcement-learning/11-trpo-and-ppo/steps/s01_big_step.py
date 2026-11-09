import numpy as np
import torch
from lab.rl_control import CartPole, VecCartPole
from lab.rl_ppo import gae
from torch import nn

ENVS, T, GAMMA, LAM = 8, 128, 0.99, 0.95  # batches of 1,024 moves


def nets(seed):
    torch.manual_seed(seed)
    actor = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
    critic = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    return actor, critic


def batch(env, obs, actor, critic, rng):
    """T moves of ENVS carts, flattened: states, actions, GAE advantages and the critic's targets."""
    cols = [[] for _ in range(6)]
    for _ in range(T):
        with torch.no_grad():
            p = torch.softmax(actor(torch.as_tensor(obs, dtype=torch.float32)), dim=1)[:, 1].numpy()
        a = (rng.random(ENVS) < p).astype(int)
        nxt, r, term, trunc, info = env.step(a)
        for col, y in zip(cols, (obs, a, r, info["final_obs"], term, term | trunc), strict=True):
            col.append(y)
        obs = nxt
    s, a, r, finals, term, ends = (torch.as_tensor(np.array(c)) for c in cols)
    x = s.float()
    with torch.no_grad():
        adv, ret = gae(r.float(), critic(x)[..., 0], critic(finals.float())[..., 0], term, ends, GAMMA, LAM)
    return obs, {"x": x.reshape(-1, 4), "a": a.reshape(-1), "adv": adv.reshape(-1), "ret": ret.reshape(-1)}


def pg_loss(actor, critic, b):
    logp = torch.distributions.Categorical(logits=actor(b["x"])).log_prob(b["a"])
    return -(logp * b["adv"]).mean() + 0.5 * ((critic(b["x"])[:, 0] - b["ret"]) ** 2).mean()


def train(actor, critic, env, obs, rng, batches):
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    for _ in range(batches):
        obs, b = batch(env, obs, actor, critic, rng)
        opt.zero_grad()
        pg_loss(actor, critic, b).backward()
        opt.step()
    return obs


def mean_length(actor, seed, episodes=20):
    """The policy as it acts in training, sampled: mean episode length over 20 episodes, at most 500."""
    env, rng, total = CartPole(), np.random.default_rng(seed), 0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            with torch.no_grad():
                p = torch.softmax(actor(torch.as_tensor(obs, dtype=torch.float32)), dim=0)[1].item()
            obs, _, terminated, truncated, _ = env.step(int(rng.random() < p))
            over, total = terminated or truncated, total + 1
    return total / episodes


def kl(old_logits, new_logits):
    """Mean KL(old || new) over the batch's states, as a tensor."""
    old, new = torch.log_softmax(old_logits, 1), torch.log_softmax(new_logits, 1)
    return (old.exp() * (old - new)).sum(1).mean()


print("seed  before  KL of the step  after  25 batches later")
for seed in range(5):
    actor, critic = nets(seed)
    env, rng = VecCartPole(ENVS, seed), np.random.default_rng(seed)
    obs = train(actor, critic, env, env.reset(), rng, 150)
    before = mean_length(actor, seed)
    obs, b = batch(env, obs, actor, critic, rng)
    old_logits = actor(b["x"]).detach()
    logp = torch.distributions.Categorical(logits=actor(b["x"])).log_prob(b["a"])
    grads = torch.autograd.grad((logp * b["adv"]).mean(), list(actor.parameters()))
    norm = torch.sqrt(sum((g**2).sum() for g in grads))
    with torch.no_grad():
        for p, g in zip(actor.parameters(), grads, strict=True):
            p += g / norm  # one step of length 1 in parameter space, uphill
    step_kl, after = kl(old_logits, actor(b["x"])).item(), mean_length(actor, seed)
    train(actor, critic, env, obs, rng, 25)
    print(f"{seed:4d}  {before:6.1f}  {step_kl:14.3f}  {after:5.1f}  {mean_length(actor, seed):17.1f}")
