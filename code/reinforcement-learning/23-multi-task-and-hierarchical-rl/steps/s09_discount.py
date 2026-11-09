from collections import deque

import numpy as np

ROOMS = ["#############",
         "#     #     #",
         "#     #     #",
         "#           #",
         "#     #     #",
         "#     #     #",
         "## ####     #",
         "#     ### ###",
         "#     #     #",
         "#     #     #",
         "#           #",
         "#     #     #",
         "#############"]
CELLS = [(r, c) for r, row in enumerate(ROOMS) for c, ch in enumerate(row) if ch == " "]
INDEX = {cell: i for i, cell in enumerate(CELLS)}
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
HALLS = [INDEX[h] for h in ((3, 6), (6, 2), (7, 9), (10, 6))]
START, GOAL = INDEX[(1, 1)], INDEX[(9, 9)]


def step(s, a):
    r, c = CELLS[s]
    dr, dc = MOVES[a]
    return INDEX.get((r + dr, c + dc), s)  # into a wall: stay


def room(s):
    """0 to 3 for the rooms, -1 for a hallway."""
    r, c = CELLS[s]
    return -1 if s in HALLS else (r > 6 if c < 6 else r > 7) * 2 + (c > 6)


def hallway_options():
    """Eight options, two per room: a shortest-path policy from anywhere in the room to one of its hallways. Each is
    (room, target hallway, policy as a dict cell -> action)."""
    options = []
    for k in range(4):
        cells = [s for s in range(len(CELLS)) if room(s) == k]
        for h in [h for h in HALLS if any(step(h, a) in cells for a in range(4))]:
            policy, frontier = {}, deque([h])
            while frontier:  # breadth-first search back from the hallway, inside the room
                t = frontier.popleft()
                for s in cells:
                    for a in range(4):
                        if s not in policy and step(s, a) == t:
                            policy[s] = a
                            frontier.append(s)
            options.append((k, h, policy))
    return options


def act(s, a, rng):
    """The paper's noise: the intended move with probability 2/3, each other one with 1/9."""
    return step(s, a if rng.random() < 2 / 3 else rng.choice([b for b in range(4) if b != a]))


def run(choice, s, options, rng, gamma):
    """Execute primitive 0-3 or option 4+ from s to its end. Returns the end state, the discounted reward (1 at the
    goal), the number of steps k, and whether the goal was reached."""
    k = 0
    while True:
        a = choice if choice < 4 else options[choice - 4][2][s]
        s, k = act(s, a, rng), k + 1
        if s == GOAL:
            return s, gamma ** (k - 1), k, True
        if choice < 4 or s not in options[choice - 4][2]:  # a primitive ends at once; an option on leaving its room
            return s, 0.0, k, False


def smdp_q(options, episodes=300, seed=0, gamma=0.9, lr=0.125, eps=0.1, discount=lambda gamma, k: gamma**k):
    """SMDP Q-learning over the primitives and the options available in each cell. Returns steps per episode."""
    rng, Q, steps = np.random.default_rng(seed), np.zeros((len(CELLS), 4 + len(options))), []
    for _ in range(episodes):
        s, total = START, 0
        while total < 2000:
            ok = [c for c in range(4 + len(options)) if c < 4 or s in options[c - 4][2]]
            best = [c for c in ok if Q[s, c] == max(Q[s, ok])]
            c = rng.choice(ok) if rng.random() < eps else rng.choice(best)
            s2, r, k, done = run(c, s, options, rng, gamma)
            ok2 = [d for d in range(4 + len(options)) if d < 4 or s2 in options[d - 4][2]]
            Q[s, c] += lr * (r + (0 if done else discount(gamma, k) * Q[s2, ok2].max()) - Q[s, c])
            s, total = s2, total + k
            if done:
                break
        steps.append(total)
    return np.array(steps), Q


def greedy_value(Q, options, episodes=2000, seed=99, gamma=0.9):
    """What the greedy policy over Q really earns from the start: the mean of gamma^(steps - 1), by simulation."""
    rng, total = np.random.default_rng(seed), 0.0
    for _ in range(episodes):
        s, k = START, 0
        while k < 2000:
            ok = [c for c in range(4 + len(options)) if c < 4 or s in options[c - 4][2]]
            s, r, n, done = run(max(ok, key=lambda c: Q[s, c]), s, options, rng, gamma)
            total, k = total + (gamma**k * r if done else 0.0), k + n
            if done:
                break
    return total / episodes


for name, discount in (("gamma^k", lambda gamma, k: gamma**k), ("gamma", lambda gamma, k: gamma)):
    runs = [smdp_q(hallway_options(), seed=seed, discount=discount) for seed in range(10)]
    believed = np.mean([Q[START].max() for _, Q in runs])
    earned = np.mean([greedy_value(Q, hallway_options()) for _, Q in runs])
    print(f"discount {name:7s} across an option: value believed at the start {believed:.3f}, earned {earned:.3f}; "
          f"steps per episode, 251-300 {np.mean([steps[250:].mean() for steps, _ in runs]):.1f}")
