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


def fqe(log, policy, seed, updates=3000):
    """Fitted Q evaluation: the Q-function of a fixed greedy policy, fitted on the log alone."""
    s, a, r, s2, done = log
    torch.manual_seed(seed)
    rng, q, target = np.random.default_rng(seed), net(), net()
    target.load_state_dict(q.state_dict())
    optimiser = torch.optim.Adam(q.parameters(), lr=1e-3)
    with torch.no_grad():
        next_a = policy(s2).argmax(1, keepdim=True)
    for k in range(updates):
        i = torch.from_numpy(rng.integers(len(a), size=64))
        with torch.no_grad():
            y = r[i] + 0.99 * (1 - done[i]) * target(s2[i]).gather(1, next_a[i]).squeeze(1)
        loss = ((q(s[i]).gather(1, a[i].long()[:, None]).squeeze(1) - y) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if k % 10 == 9:  # a target copied ten times as often as in training, so values reach the horizon
            target.load_state_dict(q.state_dict())
    return q


@torch.no_grad()
def estimate(q, policy, starts):
    """The policy's estimated discounted return: its fitted Q at the start states, at its own actions."""
    return q(starts).gather(1, policy(starts).argmax(1, keepdim=True)).mean().item()


CANDIDATES = {"naive": 0.0, "CQL 1": 1.0, "CQL 5": 5.0}


CHOSEN = {"random": "CQL 5", "medium": "CQL 1", "expert": "CQL 5"}  # written down from s07 before the door opens


@torch.no_grad()
def true_returns(policy, episodes=10):
    """The locked door: the greedy policy run in the real environment from reset seeds 10,000 on. The return and
    the discounted return of each episode."""
    env, out = CartPole(), []
    for e in range(episodes):
        s, done, total, discounted = env.reset(seed=10_000 + e), False, 0.0, 0.0
        while not done:
            s, r, terminated, truncated, _ = env.step(int(policy(torch.tensor(s, dtype=torch.float32)).argmax()))
            discounted += 0.99 ** total * r
            total, done = total + r, terminated or truncated
        out.append((total, discounted))
    return np.array(out)


def policies(log, seed):
    """Every method of the project, trained on one log."""
    out = {"cloning": clone(log, seed)}
    for label, alpha in CANDIDATES.items():
        out[label] = offline_dqn(log, seed, alpha=alpha)[0]
    return out


log, returns, _ = make_log(*LOGS["expert"])
shuffled = [log[0], log[1][torch.randperm(len(log[1]), generator=torch.Generator().manual_seed(0))], *log[2:]]
naive_policy = offline_dqn(log, 0)[0]
naive = true_returns(naive_policy)[:, 0]
for label, policy in (("CQL 5", offline_dqn(log, 0, alpha=5.0)[0]), ("naive, alpha 0", naive_policy),
                      ("CQL 5, actions shuffled", offline_dqn(shuffled, 0, alpha=5.0)[0])):
    truth = true_returns(policy)[:, 0]
    print(f"expert log, chosen {label}: true return {truth.mean():5.1f}; acceptance test "
          f"{'passed' if accept(truth, naive, returns.mean(), True) else 'FAILED'}")
