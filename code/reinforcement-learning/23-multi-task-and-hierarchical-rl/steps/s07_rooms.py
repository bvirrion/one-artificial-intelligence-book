from collections import deque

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


print(f"{len(CELLS)} cells, {len(HALLS)} hallways; {len(hallway_options())} hallway options, policies over "
      f"{[len(o[2]) for o in hallway_options()]} cells")
