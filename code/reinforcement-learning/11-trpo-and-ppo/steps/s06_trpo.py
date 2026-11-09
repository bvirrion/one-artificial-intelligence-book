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
    """TRPO for the actor, one constrained step per batch; Adam for the critic, as before."""
    opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    kls, fractions = [], []
    for _ in range(batches):
        obs, b = batch(env, obs, actor, critic, rng)
        old_logits = actor(b["x"]).detach()
        fractions.append(trpo_step(actor, b))
        for _ in range(epochs):
            for idx in torch.randperm(ENVS * T).chunk(minibatches):
                opt.zero_grad()
                (0.5 * ((critic(b["x"][idx])[:, 0] - b["ret"][idx]) ** 2).mean()).backward()
                opt.step()
        kls.append(kl(old_logits, actor(b["x"])).item())
    return obs, kls, fractions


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


def trpo_step(actor, b, delta=0.01):
    """Maximise the surrogate subject to KL(old || new) <= delta. Returns the fraction of the full step taken."""
    params = list(actor.parameters())
    old_logits = actor(b["x"]).detach()
    logp_old = torch.log_softmax(old_logits, 1).gather(1, b["a"][:, None])[:, 0]

    def surrogate():
        logp = torch.log_softmax(actor(b["x"]), 1).gather(1, b["a"][:, None])[:, 0]
        return (torch.exp(logp - logp_old) * b["adv"]).mean()

    g = flat_grad(surrogate(), params)
    s = conjugate_gradient(lambda d: fisher_vector_product(actor, b["x"], d), g)
    full = torch.sqrt(2 * delta / (s @ fisher_vector_product(actor, b["x"], s))) * s  # 0.5 s'Fs = delta
    theta = nn.utils.parameters_to_vector(params).detach()
    with torch.no_grad():
        before = surrogate()
        for fraction in 0.5 ** np.arange(10):  # the line search: halve until both checks pass
            nn.utils.vector_to_parameters(theta + fraction * full, params)
            if kl(old_logits, actor(b["x"])) <= delta and surrogate() > before:
                return fraction
        nn.utils.vector_to_parameters(theta, params)
    return 0.0


print("TRPO, delta 0.01, one step per batch; 60 batches")
print("seed  mean length  KL per batch: median  largest  full steps")
for seed in range(5):
    actor, critic = nets(seed)
    env, rng = VecCartPole(ENVS, seed), np.random.default_rng(seed)
    _, kls, fractions = train(actor, critic, env, env.reset(), rng, 60)
    print(f"{seed:4d}  {mean_length(actor, seed):11.1f}  {np.median(kls):19.4f}  {max(kls):7.4f}  "
          f"{np.mean(np.array(fractions) == 1):10.2f}")
