import numpy as np
import torch
from lab.rl_control import CartPole, VecCartPole
from lab.rl_ppo import clipped_policy_loss, gae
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


def ppo_loss(actor, critic, b):
    logp = torch.distributions.Categorical(logits=actor(b["x"])).log_prob(b["a"])
    loss, _, clip_fraction = clipped_policy_loss(logp, b["logp_old"], b["adv"])
    return loss + 0.5 * ((critic(b["x"])[:, 0] - b["ret"]) ** 2).mean(), clip_fraction


def train(actor, critic, env, obs, rng, batches, epochs=10, minibatches=4):
    """Each batch is used for epochs x minibatches steps. Returns the KL each batch's steps moved the policy."""
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    kls, clipped = [], []
    for _ in range(batches):
        obs, b = batch(env, obs, actor, critic, rng)
        old_logits = actor(b["x"]).detach()
        for _ in range(epochs):
            for idx in torch.randperm(ENVS * T).chunk(minibatches):
                b["logp_old"] = torch.distributions.Categorical(logits=actor(b["x"])).log_prob(b["a"]).detach()
                loss, clip_fraction = ppo_loss(actor, critic, {k: v[idx] for k, v in b.items()})
                opt.zero_grad()
                loss.backward()
                opt.step()
        kls.append(kl(old_logits, actor(b["x"])).item())
        clipped.append(clip_fraction)
    return obs, kls, clipped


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


print("PPO with logp_old recomputed before every minibatch; 60 batches")
print("seed  mean length  KL per batch: median  largest  clip fraction, last minibatch: median")
for seed in range(5):
    actor, critic = nets(seed)
    env, rng = VecCartPole(ENVS, seed), np.random.default_rng(seed)
    _, kls, clipped = train(actor, critic, env, env.reset(), rng, 60)
    print(f"{seed:4d}  {mean_length(actor, seed):11.1f}  {np.median(kls):19.4f}  {max(kls):7.3f}  "
          f"{np.median(clipped):35.3f}")
