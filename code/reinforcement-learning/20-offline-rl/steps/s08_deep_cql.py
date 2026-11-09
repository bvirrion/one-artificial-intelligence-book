import numpy as np
import torch
from lab.rl_control import CartPole
from lab.rl_envs import GridWorld
from torch import nn

GAMMA = 0.95


def grid():
    """5 x 5, five walls, a cost of 1 a step, the goal in the far corner; at most 50 steps."""
    return GridWorld(5, 5, walls=[(1, 1), (1, 3), (3, 1), (3, 2), (2, 3)], rewards={(4, 4): -1.0}, cost=-1.0,
                     limit=50)


def logger(eps):
    """The logging policy: right or down at random; with chance eps, any of the four moves instead."""
    def act(s, rng):
        return int(rng.integers(4)) if rng.random() < eps else int(rng.choice([1, 2]))
    return act


def collect(env, act, episodes, seed):
    """A log of (s, a, r, s', terminated) from whole episodes of act."""
    rng, log, returns = np.random.default_rng(seed), [], []
    for _ in range(episodes):
        s, total, done = env.reset(seed=int(rng.integers(2**31))), 0.0, False
        while not done:
            a = act(s, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            log.append((s, a, r, s2, terminated))
            s, total, done = s2, total + r, terminated or truncated
        returns.append(total)
    return log, returns



def arrays(log, n_states):
    """The log as arrays, and the count of each pair (s, a)."""
    s, a, r, s2, done = (np.array(x) for x in zip(*log, strict=True))
    counts = np.zeros((n_states, 4))
    np.add.at(counts, (s, a), 1)
    return s, a, r, s2, done, counts


def fitted_q(log, n_states, iterations=200, least=0):
    """Fitted Q-iteration on a table: each sweep sets Q(s, a) to the mean of r + gamma max Q(s', .) over the log's
    transitions from (s, a). A pair the log never tried keeps its initial 0. With least > 0, the max, and the greedy
    policy, use only the moves the log tried at least `least` times: a behaviour constraint."""
    s, a, r, s2, done, counts = arrays(log, n_states)
    allowed = counts >= least if least else np.ones_like(counts, bool)
    q = np.zeros((n_states, 4))
    for _ in range(iterations):
        v = np.where(allowed.any(1), np.where(allowed, q, -np.inf).max(1), 0.0)
        total = np.zeros_like(q)
        np.add.at(total, (s, a), r + GAMMA * v[s2] * ~done)
        q = np.where(counts > 0, total / np.maximum(counts, 1), q)
    residual = r + GAMMA * v[s2] * ~done - q[s, a]
    return np.where(allowed, q, -np.inf), float(np.mean(residual**2))


def exact_q(env):
    """The true optimal Q, by value iteration on the grid's model."""
    P, r, terminal = env.arrays()
    q = np.zeros((env.n_states, 4))
    for _ in range(1000):
        q = r + GAMMA * P @ np.where(terminal, 0.0, q.max(1))
    return q


def play(env, q):
    """The return of the greedy policy of q, from the start, within the grid's 50 steps."""
    s, total, done = env.reset(), 0.0, False
    while not done:
        s, r, terminated, truncated, _ = env.step(int(q[s].argmax()))
        total, done = total + r, terminated or truncated
    return total



def first_moves(env, q, n=6):
    s, moves = env.reset(), []
    for _ in range(n):
        a = int(q[s].argmax())
        moves.append(f"{divmod(s, env.cols)} {'URDL'[a]}")
        s, *_ = env.step(a)
    return "; ".join(moves)



def conservative(target, beta, mu, alpha):
    """CQL's tabular update for one state: the Bellman target, lowered by alpha (mu / beta - 1)."""
    return target - alpha * (mu / beta - 1)


def cql(log, n_states, alpha, iterations=200, inner=100):
    """Conservative Q-learning on a table, mu the softmax of Q: each sweep takes gradient steps on
    alpha (logsumexp Q(s, .) - E_beta Q(s, a)) + E_beta (Q(s, a) - target)^2 / 2, state by state."""
    s, a, r, s2, done, counts = arrays(log, n_states)
    beta, live = counts / np.maximum(counts.sum(1, keepdims=True), 1), counts.sum(1, keepdims=True) > 0
    q = np.zeros((n_states, 4))
    for _ in range(iterations):
        total = np.zeros_like(q)
        np.add.at(total, (s, a), r + GAMMA * q.max(1)[s2] * ~done)
        target = total / np.maximum(counts, 1)
        for _ in range(inner):
            mu = np.exp(q - q.max(1, keepdims=True))
            mu /= mu.sum(1, keepdims=True)
            q -= 0.5 / max(1.0, alpha) * (alpha * (mu - beta) + beta * (q - target)) * live
    return q


def sweep(eps, episodes, seed):
    """One log, and the greedy return of each method on it."""
    env = grid()
    log, _ = collect(env, logger(eps), episodes, seed)
    counts = arrays(log, env.n_states)[5]
    coverage = (counts > 0).sum() / 76
    return coverage, [play(env, fitted_q(log, env.n_states)[0]), play(env, fitted_q(log, env.n_states, least=1)[0]),
                      play(env, cql(log, env.n_states, 1.0))]


def controller(state, rng, noise=0.2):
    """A hand-written balancer: push toward the side the pole leans to, with its speed; a random push with chance
    noise. It never drops the pole in 500 steps."""
    if rng.random() < noise:
        return int(rng.integers(2))
    x, speed, angle, spin = state
    return int(angle + 0.5 * spin + 0.05 * x + 0.1 * speed > 0)


def cartpole_log(episodes=20, seed=0):
    env, rng, log = CartPole(), np.random.default_rng(seed), []
    for e in range(episodes):
        s, done = env.reset(seed=1000 * seed + e), False
        while not done:
            a = controller(s, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            log.append((s, a, r, s2, terminated))
            s, done = s2, terminated or truncated
    return [torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*log, strict=True)]


def q_net():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def offline_dqn(log, seed, updates=5000, alpha=0.0):
    """DQN on a fixed log, with a target network copied every 100 updates; alpha > 0 adds CQL's penalty."""
    s, a, r, s2, done = log
    torch.manual_seed(seed)
    rng, q, target = np.random.default_rng(seed), q_net(), q_net()
    target.load_state_dict(q.state_dict())
    optimiser = torch.optim.Adam(q.parameters(), lr=1e-3)
    for k in range(updates):
        i = torch.from_numpy(rng.integers(len(a), size=64))
        out = q(s[i])
        with torch.no_grad():
            y = r[i] + 0.99 * (1 - done[i]) * target(s2[i]).max(1).values
        taken = out.gather(1, a[i].long()[:, None]).squeeze(1)
        loss = ((taken - y) ** 2).mean() + alpha * (torch.logsumexp(out, 1) - taken).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if k % 100 == 99:
            target.load_state_dict(q.state_dict())
    return q, loss.item()


@torch.no_grad()
def balance(q, episodes=10):
    """Mean return of the greedy policy over 10 episodes of CartPole (at most 500)."""
    env, total = CartPole(), 0.0
    for e in range(episodes):
        s, done = env.reset(seed=10_000 + e), False
        while not done:
            s, r, terminated, truncated, _ = env.step(int(q(torch.tensor(s, dtype=torch.float32)).argmax()))
            total, done = total + r, terminated or truncated
    return total / episodes


def clone(log, seed, updates=5000):
    """Behavioural cloning on the same log: the same network, trained to predict the logged push."""
    s, a = log[0], log[1].long()
    torch.manual_seed(seed)
    rng, policy = np.random.default_rng(seed), q_net()
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(updates):
        i = torch.from_numpy(rng.integers(len(a), size=64))
        loss = nn.functional.cross_entropy(policy(s[i]), a[i])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return policy


log = cartpole_log()
for seed in range(3):
    q = offline_dqn(log, seed, alpha=1.0)[0]
    with torch.no_grad():
        mean_q = q(log[0]).mean().item()
    print(f"seed {seed}: CQL (alpha 1) mean Q on the log {mean_q:5.1f}, return {balance(q):5.1f}; behavioural cloning, "
          f"return {balance(clone(log, seed)):5.1f}")
