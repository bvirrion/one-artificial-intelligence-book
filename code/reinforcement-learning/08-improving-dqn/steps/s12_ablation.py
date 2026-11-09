import copy
from collections import deque

import numpy as np
import torch
from lab.rl_control import CartPole, Catch
from lab.rl_replay import ReplayBuffer
from lab.rl_stats import bootstrap_ci, iqm
from torch import nn

ATOMS = torch.linspace(-10.0, 10.0, 51)
ALL = {"double", "dueling", "prioritised", "multi-step", "distributional"}


class Net(nn.Module):
    def __init__(self, n_in, n_actions, parts):
        super().__init__()
        self.k = 51 if "distributional" in parts else 1
        self.n_actions, self.dueling = n_actions, "dueling" in parts
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.a = nn.Linear(64, n_actions * self.k)
        self.v = nn.Linear(64, self.k)

    def forward(self, x):
        """Logits or values, shape (batch, actions, k)."""
        h = self.body(x)
        a = self.a(h).view(-1, self.n_actions, self.k)
        return self.v(h)[:, None, :] + a - a.mean(dim=1, keepdim=True) if self.dueling else a

    def q(self, x):
        out = self(x)
        return (torch.softmax(out, dim=2) * ATOMS).sum(dim=2) if self.k > 1 else out[:, :, 0]


def project(probs, r, discount):
    """As in s11, with the discount per sample; zero discount at an ending."""
    moved = (r[:, None] + discount[:, None] * ATOMS[None, :]).clamp(-10.0, 10.0)
    b = (moved + 10.0) / 0.4
    lower, upper = b.floor().long(), b.ceil().long()
    lower[(upper > 0) & (lower == upper)] -= 1
    upper[(lower < 50) & (lower == upper)] += 1
    out = torch.zeros_like(probs)
    out.scatter_add_(1, lower, probs * (upper - b))
    out.scatter_add_(1, upper, probs * (b - lower))
    return out


def score(net, task, episodes, seed=1000):
    env, total = TASKS[task][0](), 0.0
    for i in range(episodes):
        s, over = env.reset(seed + i), False
        while not over:
            with torch.no_grad():
                a = int(net.q(torch.as_tensor(s, dtype=torch.float32)[None]).argmax())
            s, r, terminated, truncated, _ = env.step(a)
            total += r
            over = terminated or truncated
    return total / episodes


TASKS = {"Catch": (Catch, 50, 3, 2000, 50, 1.0), "CartPole": (CartPole, 4, 2, 10000, 5, 0.1)}


def store(buffer, extra, recent, s2, terminated, flush):
    """Turn the oldest of the last n moves into one transition, or all of them when the episode is over."""
    while recent and (len(recent) == recent.maxlen or flush):
        s, a, _ = recent[0]
        extra["discount"][buffer.next] = 0.0 if terminated else 0.99 ** len(recent)
        extra["priority"][buffer.next] = extra["priority"][:buffer.size].max() if buffer.size else 1.0
        buffer.add(s, a, sum(0.99**k * r for k, (_, _, r) in enumerate(recent)), s2, terminated)
        recent.popleft()
        if not flush:
            break


def update(net, frozen, opt, buffer, extra, parts, rng):
    if "prioritised" in parts:
        p = extra["priority"][:buffer.size] ** 0.6
        p /= p.sum()
        idx = rng.choice(buffer.size, 32, p=p)
        w = (buffer.size * p[idx]) ** -0.4
        w = torch.as_tensor(w / w.max(), dtype=torch.float32)
    else:
        idx, w = rng.integers(0, buffer.size, 32), torch.ones(32)
    xs, acts, rs, xs2 = (torch.as_tensor(v[idx]) for v in (buffer.s, buffer.a, buffer.r, buffer.s2))
    discount, rows = torch.as_tensor(extra["discount"][idx]), torch.arange(32)
    with torch.no_grad():
        choice = (net if "double" in parts else frozen).q(xs2).argmax(dim=1)
        if net.k > 1:
            target = project(torch.softmax(frozen(xs2)[rows, choice], dim=1), rs, discount)
        else:
            target = rs + discount * frozen.q(xs2)[rows, choice]
    out = net(xs)[rows, acts]
    if net.k > 1:
        each = -(target * torch.log_softmax(out, dim=1)).sum(dim=1)
    else:
        each = nn.functional.smooth_l1_loss(out[:, 0], target, reduction="none")
    loss = (w * each).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    extra["priority"][idx] = each.detach().numpy() + 1e-3


def train(parts, task, seed):
    """Greedy score at 8 checks. The training reward is scaled so that values fit the atoms' range."""
    make_env, n_in, n_actions, moves, episodes, scale = TASKS[task]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(n_in, n_actions, parts)
    frozen = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env = make_env()
    buffer = ReplayBuffer(10000, env.obs_shape, (), seed)
    extra = {"discount": np.zeros(10000, np.float32), "priority": np.zeros(10000)}
    recent = deque(maxlen=3 if "multi-step" in parts else 1)
    s, curve = env.reset(seed), []
    for t in range(1, moves + 1):
        if rng.random() < max(0.05, 1 - 0.95 * t / (moves / 2)):
            a = int(rng.integers(n_actions))
        else:
            with torch.no_grad():
                a = int(net.q(torch.as_tensor(s, dtype=torch.float32)[None]).argmax())
        s2, r, terminated, truncated, _ = env.step(a)
        recent.append((s, a, r * scale))
        store(buffer, extra, recent, s2, terminated, terminated or truncated)
        if buffer.size >= 64:
            update(net, frozen, opt, buffer, extra, parts, rng)
        if t % 200 == 0:
            frozen.load_state_dict(net.state_dict())
        s = env.reset() if terminated or truncated else s2
        if t % (moves // 8) == 0:
            curve.append(score(net, task, episodes))
    return curve


VARIANTS = {"DQN": set(), "all five": ALL} | {f"no {part}": ALL - {part} for part in sorted(ALL)}



def table(task, seeds):
    """Area under the curve: the mean of the 8 checks, per seed. Then IQM and interval over seeds."""
    areas = {name: [float(np.mean(train(parts, task, seed))) for seed in seeds] for name, parts in VARIANTS.items()}
    for name, xs in areas.items():
        low, high = bootstrap_ci(xs, iqm)
        print(f"{name:18s} {iqm(xs):6.2f} [{low:5.2f}, {high:5.2f}]   seeds: " + " ".join(f"{x:5.2f}" for x in xs))
    return areas


if __name__ == "__main__":
    print("Catch, 2000 moves, 3 seeds: mean greedy score over 8 checks (1 is perfect from the start)")
    areas = table("Catch", range(3))
    for seed in range(3):
        order = sorted(areas, key=lambda name, seed=seed: -areas[name][seed])
        print(f"ranked by seed {seed} alone: " + ", ".join(order))
