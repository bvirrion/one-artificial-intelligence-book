import numpy as np
import torch
from lab.rl_control import CartPole
from lab.rl_stats import bootstrap_ci
from torch import nn


def accept(chosen, naive, log_mean, naive_should_fail):
    """The acceptance test, written before any method: the chosen policy's true returns (one per evaluation episode)
    must average at least the log's mean return; where the audit predicts that the naive method fails, the chosen
    policy's 95% interval must also lie above the naive method's."""
    ok = float(np.mean(chosen)) >= log_mean
    if naive_should_fail:
        ok = ok and bootstrap_ci(chosen, stat=np.mean)[0] > bootstrap_ci(naive, stat=np.mean)[1]
    return ok


def controller(state, rng, noise):
    """A hand-written balancer: push toward the side the pole leans to; with chance noise, a random push instead."""
    if rng.random() < noise:
        return int(rng.integers(2))
    x, speed, angle, spin = state
    return int(angle + 0.5 * spin + 0.05 * x + 0.1 * speed > 0)


def make_log(noise, seed, size=10_000):
    """Whole episodes of the controller until the log holds at least size transitions. Episode e starts from reset
    seed 1000 * seed + e; evaluation uses seeds from 10,000 on, never seen in a log. Returns the log, each episode's
    return, and the start states."""
    env, rng, rows, returns, starts = CartPole(), np.random.default_rng(seed), [], [], []
    while len(rows) < size:
        s, done, total = env.reset(seed=1000 * seed + len(returns)), False, 0.0
        starts.append(s)
        while not done:
            a = controller(s, rng, noise)
            s2, r, terminated, truncated, _ = env.step(a)
            rows.append((s, a, r, s2, terminated))
            s, done, total = s2, terminated or truncated, total + r
        returns.append(total)
    log = [torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*rows, strict=True)]
    return log, np.array(returns), torch.tensor(np.array(starts), dtype=torch.float32)


LOGS = {"random": (1.0, 1), "medium": (0.5, 2), "expert": (0.05, 3)}


def audit(log, returns, seed):
    """What the log can and cannot teach: pushes per side, terminal share, how far the pole leans, and a leak check."""
    s, a, _, _, done = log
    lean = s[:, 2].abs().numpy()
    first_seed, last_seed = 1000 * seed, 1000 * seed + len(returns) - 1
    return {"right": float(a.mean()), "terminal": float(done.mean()), "lean>0.1": float((lean > 0.1).mean()),
            "max lean": float(lean.max()), "leak": last_seed >= 10_000 or first_seed >= 10_000}


def net():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def clone(log, seed, updates=3000):
    """Behavioural cloning: a network trained to predict the logged push from the state."""
    s, a = log[0], log[1].long()
    torch.manual_seed(seed)
    rng, policy = np.random.default_rng(seed), net()
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(updates):
        i = torch.from_numpy(rng.integers(len(a), size=64))
        loss = nn.functional.cross_entropy(policy(s[i]), a[i])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return policy


@torch.no_grad()
def agreement(policy, log):
    """How often the policy's greedy push matches the logged one."""
    return float((policy(log[0]).argmax(1) == log[1].long()).float().mean())


def offline_dqn(log, seed, updates=3000, alpha=0.0):
    """DQN on the fixed log, discount 0.99, a target network copied every 100 updates; alpha > 0 adds CQL's penalty,
    the log-sum-exp of all Q-values minus the logged action's."""
    s, a, r, s2, done = log
    torch.manual_seed(seed)
    rng, q, target = np.random.default_rng(seed), net(), net()
    target.load_state_dict(q.state_dict())
    optimiser = torch.optim.Adam(q.parameters(), lr=1e-3)
    for k in range(updates):
        i = torch.from_numpy(rng.integers(len(a), size=64))
        out = q(s[i])
        with torch.no_grad():
            y = r[i] + 0.99 * (1 - done[i]) * target(s2[i]).max(1).values
        taken = out.gather(1, a[i].long()[:, None]).squeeze(1)
        bellman = ((taken - y) ** 2).mean()
        loss = bellman + alpha * (torch.logsumexp(out, 1) - taken).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if k % 100 == 99:
            target.load_state_dict(q.state_dict())
    return q, bellman.item()


@torch.no_grad()
def q_report(q, log, starts):
    """Mean Q at the logged actions, at the other action, and of the greedy action at the episodes' start states."""
    out, a = q(log[0]), log[1].long()[:, None]
    return (out.gather(1, a).mean().item(), out.gather(1, 1 - a).mean().item(), q(starts).max(1).values.mean().item())


for name, (noise, seed) in LOGS.items():
    log, _, starts = make_log(noise, seed)
    cloned = clone(log, 0)
    for alpha in (1.0, 5.0):
        q, loss = offline_dqn(log, 0, alpha=alpha)
        taken, other, start = q_report(q, log, starts)
        with torch.no_grad():
            same = float((q(log[0]).argmax(1) == cloned(log[0]).argmax(1)).float().mean())
        print(f"{name:6s}, CQL alpha {alpha:.0f}: Bellman loss {loss:6.3f}; Q at logged pushes {taken:5.1f}, "
              f"at the others {other:5.1f}, at the start {start:5.1f}; agrees with the log {agreement(q, log):.3f}, "
              f"with cloning {same:.3f}")
