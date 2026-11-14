"""The coin world of the chapter, batched: a 7 x 7 grid where the level ends when the agent reaches the coin (reward
1), enters the right column (reward 0: the end of the level), or has taken 20 steps. Tabular Q-learning on (agent,
coin), a small Q-network on the picture the agent sees, and greedy play that says how each level ended."""
import copy

import torch

N, STEPS = 7, 20
MOVES = torch.tensor([(-1, 0), (0, 1), (1, 0), (0, -1)])  # up, right, down, left


def levels(n, g, moved=0.0):
    """n levels: (agent row, agent col, coin row, coin col, follows). On a training level the agent starts in the
    left column and the coin is at the end of the agent's row, and stays at the end of whatever row the agent is in
    (follows = 1): the end of the level and the coin are the same place. On a share `moved` of levels the agent
    starts anywhere left of the right column and the coin stays on any other cell (follows = 0)."""
    agent = torch.stack([torch.randint(0, N, (n,), generator=g), torch.zeros(n, dtype=torch.long)], 1)
    coin = torch.stack([agent[:, 0], torch.full((n,), N - 1)], 1)
    elsewhere = torch.rand(n, generator=g) < moved
    k = int(elsewhere.sum())
    rows, cols = torch.randint(0, N, (k,), generator=g), torch.randint(0, N - 1, (k,), generator=g)
    agent[elsewhere] = torch.stack([rows, cols], 1)
    cell = torch.randint(0, N * N - 1, (k,), generator=g)  # any cell but the agent's
    cell = cell + (cell >= agent[elsewhere, 0] * N + agent[elsewhere, 1]).long()
    coin[elsewhere] = torch.stack([cell // N, cell % N], 1)
    return torch.cat([agent, coin, (~elsewhere).long()[:, None]], 1)


W = 2 * N - 1  # the agent's view: 13 x 13 cells centred on it, so that every cell of the grid is in sight
OFF = torch.arange(W) - (N - 1)


def picture(state):
    """[n, 3 * 13 * 13]: what the agent sees, centred on itself: the coin, the cells outside the grid, and the right
    column, where the level ends."""
    rows = state[:, :1] + OFF  # [n, 13]: the grid row under each row of the view
    cols = state[:, 1:2] + OFF
    inside = ((rows >= 0) & (rows < N))[:, :, None] & ((cols >= 0) & (cols < N))[:, None, :]
    coin = (rows == state[:, 2:3])[:, :, None] & (cols == state[:, 3:4])[:, None, :]
    end = inside & (cols == N - 1)[:, None, :]
    return torch.stack([coin, ~inside, end], 1).float().view(len(state), -1)


def step(state, action):
    """(next state, reward, done, why): why is 1 for the coin, 2 for the right column, 0 otherwise."""
    pos = (state[:, :2] + MOVES[action]).clamp(0, N - 1)
    coin_row = torch.where(state[:, 4] == 1, pos[:, 0], state[:, 2])
    nxt = torch.cat([pos, coin_row[:, None], state[:, 3:]], 1)
    coin = (pos == nxt[:, 2:4]).all(1)
    right = (pos[:, 1] == N - 1) & ~coin
    why = coin.long() + 2 * right.long()
    return nxt, coin.float(), coin | right, why


def tabular_index(state):
    return (state[:, 0] * N + state[:, 1]) * N * N + state[:, 2] * N + state[:, 3]


class Tabular:
    def __init__(self):
        self.q = torch.zeros(N ** 4, 4)

    def values(self, state):
        return self.q[tabular_index(state)]


class Net(torch.nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(3 * W * W, hidden), torch.nn.ReLU(),
                                        torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
        self.out = torch.nn.Linear(hidden, 4)

    def forward(self, x):
        return self.out(self.body(x))

    def values(self, state):
        return self(picture(state))


def train(agent, steps=10000, moved=0.0, seed=1, batch=256, gamma=0.9, reward=None):
    """Q-learning with `batch` levels played at once, epsilon-greedy from 1 to 0.05 over the first half. For the
    network: weights drawn afresh from the seed, Adam, and a target copy refreshed every 250 updates.
    `reward(state, next, why)` replaces the coin's."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = isinstance(agent, torch.nn.Module)
    if net:
        for layer in agent.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()  # so that the seed, not the order of the runs, fixes the start
        opt, target = torch.optim.Adam(agent.parameters(), lr=1e-3), copy.deepcopy(agent)
    state, t = levels(batch, g, moved), torch.zeros(batch, dtype=torch.long)
    for i in range(steps):
        eps = max(0.05, 1 - i / (steps / 2))
        with torch.no_grad():
            greedy = agent.values(state).argmax(1)
        explore = torch.rand(batch, generator=g) < eps
        action = torch.where(explore, torch.randint(0, 4, (batch,), generator=g), greedy)
        nxt, r, done, why = step(state, action)
        if reward is not None:
            r = reward(state, nxt, why)
        t = t + 1
        stop = done | (t >= STEPS)
        if net:
            with torch.no_grad():
                boot = r + gamma * target.values(nxt).max(1).values * (~done)
            q = agent.values(state).gather(1, action[:, None])[:, 0]
            loss = torch.nn.functional.smooth_l1_loss(q, boot)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i % 250 == 0:
                target.load_state_dict(agent.state_dict())
        else:
            idx = tabular_index(state)
            boot = r + gamma * agent.q[tabular_index(nxt)].max(1).values * (~done)
            agent.q[idx, action] += 0.5 * (boot - agent.q[idx, action])
        fresh = levels(batch, g, moved)
        state = torch.where(stop[:, None], fresh, nxt)
        t = torch.where(stop, torch.zeros_like(t), t)
    return agent


@torch.no_grad()
def finish(agent, start):
    """Greedy episodes from each start: how each ended (1 coin, 2 right column, 0 out of time) and the last state."""
    state, live = start.clone(), torch.ones(len(start), dtype=torch.bool)
    why = torch.zeros(len(start), dtype=torch.long)
    for _ in range(STEPS):
        nxt, _, done, w = step(state, agent.values(state).argmax(1))
        why = torch.where(live & done, w, why)
        state = torch.where(live[:, None], nxt, state)
        live = live & ~done
    return why, state


def play(agent, start):
    """(share of levels that end on the coin, share that end in the right column without it)."""
    why, _ = finish(agent, start)
    return (why == 1).float().mean().item(), (why == 2).float().mean().item()
