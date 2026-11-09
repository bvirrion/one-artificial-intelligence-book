import copy

import numpy as np
import torch
from lab.rl_control import X_LIMIT, CartPole
from lab.rl_replay import ReplayBuffer
from lab.rl_stats import bootstrap_ci, iqm
from torch import nn

GAMMA = 0.99


def make_net():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def greedy(net, s):
    with torch.no_grad():
        return int(net(torch.as_tensor(s, dtype=torch.float32)).argmax())


def score(net, episodes=5, seed=1000):
    """The mean return of the greedy policy, with no exploring, on separate episodes."""
    env, returns = CartPole(), []
    for i in range(episodes):
        s, total, over = env.reset(seed + i), 0.0, False
        while not over:
            s, r, terminated, truncated, _ = env.step(greedy(net, s))
            total += r
            over = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


def explore_rate(t):
    return max(0.05, 1 - 0.95 * t / 10000)


def train(seed, steps=15000, replay=True, target_net=True, watch=None, loss_fn=None):
    """Either part can be switched off. No replay means a batch of one, the newest move, every move."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net()
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env = CartPole()
    buffer = ReplayBuffer(20000, (4,), (), seed)
    s = env.reset(seed)
    curve = []
    for t in range(1, steps + 1):
        a = int(rng.integers(2)) if rng.random() < explore_rate(t) else greedy(net, s)
        s2, r, terminated, truncated, _ = env.step(a)
        buffer.add(s, a, r, s2, terminated)
        if not replay or (t % 2 == 0 and buffer.size >= 64):
            batch = buffer.sample(64) if replay else (buffer.s[[buffer.next - 1]], buffer.a[[buffer.next - 1]],
                                                      buffer.r[[buffer.next - 1]], buffer.s2[[buffer.next - 1]],
                                                      buffer.terminated[[buffer.next - 1]])
            xs, acts, rs, xs2, ends = (torch.as_tensor(v) for v in batch)
            with torch.no_grad():
                bootstrap = frozen if target_net else net
                target = rs + GAMMA * (1 - ends) * bootstrap(xs2).max(dim=1).values
            loss = loss_fn(net(xs).gather(1, acts[:, None])[:, 0], target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if t % 500 == 0:
            frozen.load_state_dict(net.state_dict())
        s = env.reset() if terminated or truncated else s2
        if t % 1000 == 0:
            curve.append(score(net))
            if watch is not None:
                watch(t, net, buffer)
    return curve


def how_it_ends(net, episodes=10, seed=2000):
    """Count why greedy episodes stop: the cart, the pole, or the time limit."""
    env, cart, pole, limit = CartPole(), 0, 0, 0
    for i in range(episodes):
        s, over = env.reset(seed + i), False
        while not over:
            s, _, terminated, truncated, _ = env.step(greedy(net, s))
            over = terminated or truncated
        if truncated:
            limit += 1
        elif abs(s[0]) > X_LIMIT:
            cart += 1
        else:
            pole += 1
    return cart, pole, limit


def q_at_endings(net, buffer, last=3000):
    """Q of the moves that ended an episode. Each of them is worth exactly 1."""
    start = max(0, buffer.next - last)
    moves = np.flatnonzero(buffer.terminated[start:buffer.next] > 0) + start
    with torch.no_grad():
        return float(net(torch.as_tensor(buffer.s[moves])).gather(1, torch.as_tensor(buffer.a[moves])[:, None]).mean())


print("medians of 5 seeds. A move that ends the episode is worth exactly 1.")
print("loss     moves  return  cart off  pole down  Q(ending move)  Q(upright)  pace limit")
huber, squared = nn.functional.smooth_l1_loss, nn.functional.mse_loss
for name, loss_fn, frozen_copy in (("Huber", huber, True), ("squared", squared, True), ("no copy", huber, False)):
    rows = {}

    def watch(t, net, buffer, rows=rows):
        if t % 3000:
            return
        with torch.no_grad():
            upright = float(net(torch.zeros(4)).max())
        cart, pole, _ = how_it_ends(net)
        rows.setdefault(t, []).append((score(net), cart, pole, q_at_endings(net, buffer), upright))

    for seed in range(5):
        train(seed, target_net=frozen_copy, watch=watch, loss_fn=loss_fn)
    for t in (3000, 6000, 9000, 12000, 15000):
        m = np.median(rows[t], axis=0)
        pace = (1 - GAMMA ** (t // 500 + 1)) / (1 - GAMMA)
        print(f"{name:7s}  {t:5d}  {m[0]:6.1f}  {m[1]:8.0f}  {m[2]:9.0f}  {m[3]:14.1f}  {m[4]:10.1f}  {pace:10.1f}")
    final = [r[0] for r in rows[15000]]
    low, high = bootstrap_ci(final, iqm)
    print(f"{name}: final return, IQM {iqm(final):.1f} [{low:.1f}, {high:.1f}],",
          f"range {min(final):.1f} to {max(final):.1f}")
