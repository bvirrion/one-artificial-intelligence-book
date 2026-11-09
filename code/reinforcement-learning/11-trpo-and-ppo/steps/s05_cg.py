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


def train(actor, critic, env, obs, rng, batches, epochs=10, minibatches=4):
    """Each batch is used for epochs x minibatches steps. Returns the KL each batch's steps moved the policy."""
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    kls = []
    for _ in range(batches):
        obs, b = batch(env, obs, actor, critic, rng)
        old_logits = actor(b["x"]).detach()
        for _ in range(epochs):
            for idx in torch.randperm(ENVS * T).chunk(minibatches):
                opt.zero_grad()
                pg_loss(actor, critic, {k: v[idx] for k, v in b.items()}).backward()
                opt.step()
        kls.append(kl(old_logits, actor(b["x"])).item())
    return obs, kls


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


def flat_grad(y, params, **kw):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(y, params, **kw)])


def fisher_vector_product(actor, x, v, damping=0.01):
    """F v without forming F: F is the Hessian of the mean KL(old || new) at new = old, by double backward."""
    params = list(actor.parameters())
    logits = actor(x)
    grad_kl = flat_grad(kl(logits.detach(), logits), params, create_graph=True)
    return flat_grad(grad_kl @ v, params) + damping * v


def conjugate_gradient(fvp, g, iterations=10):
    """Solve F s = g for a symmetric positive definite F, using only products F v."""
    s, r = torch.zeros_like(g), g.clone()
    d, rr = r.clone(), r @ r
    for _ in range(iterations):
        fd = fvp(d)
        alpha = rr / (d @ fd)
        s, r = s + alpha * d, r - alpha * fd
        rr, rr_old = r @ r, rr
        d = r + (rr / rr_old) * d
    return s


actor, critic = nets(0)
env, rng = VecCartPole(ENVS, 0), np.random.default_rng(0)
obs, _ = train(actor, critic, env, env.reset(), rng, 30, epochs=1, minibatches=1)  # a policy that has learned a little
_, b = batch(env, obs, actor, critic, rng)
params = list(actor.parameters())
n = sum(p.numel() for p in params)
dist = torch.distributions.Categorical(logits=actor(b["x"]))
g = flat_grad((dist.log_prob(b["a"]) * b["adv"]).mean(), params)
# F the long way: the probability-weighted mean of the outer products of the score, over states and both actions
logp = torch.log_softmax(actor(b["x"]), 1)
F = torch.zeros(n, n)
for a in (0, 1):
    for i in range(0, ENVS * T, 64):
        rows = [flat_grad(logp[k, a], params, retain_graph=True) for k in range(i, i + 64)]
        w = logp[i:i + 64, a].exp().detach()
        F += torch.stack(rows).T @ (w[:, None] * torch.stack(rows)) / (ENVS * T)
v = torch.randn(n, generator=torch.Generator().manual_seed(1))
print(f"{n} parameters; |F v - fisher_vector_product| / |F v| = "
      f"{((F @ v + 0.01 * v - fisher_vector_product(actor, b['x'], v)).norm() / (F @ v).norm()):.1e}")
eig = torch.linalg.eigvalsh(F)
print(f"eigenvalues of F above the damping 0.01: {(eig > 0.01).sum().item()} of {n}; largest {eig[-1]:.2f}")
exact = torch.linalg.solve(F + 0.01 * torch.eye(n), g)
for k in (1, 2, 3, 5, 10):
    s = conjugate_gradient(lambda d: fisher_vector_product(actor, b["x"], d), g, k)
    print(f"conjugate gradient, {k:2d} iterations: relative error {(s - exact).norm() / exact.norm():.1e}")
