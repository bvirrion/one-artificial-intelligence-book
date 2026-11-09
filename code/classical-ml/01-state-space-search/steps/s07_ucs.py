from heapq import heappop, heappush

MAZE = [
    "#################################",
    "#                               #",
    "#            ~~~~~              #",
    "#     ##     ~~~~~     ##       #",
    "#     ##     ~~~~~     ##       #",
    "#S    ##     ~~~~~     ##      G#",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#################################",
]


def find(symbol):
    for r, row in enumerate(MAZE):
        c = row.find(symbol)
        if c >= 0:
            return r, c
    raise ValueError(symbol)


def neighbours(cell):
    r, c = cell
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        if MAZE[r + dr][c + dc] != "#":
            yield r + dr, c + dc


def cost(cell):
    r, c = cell
    return 5 if MAZE[r][c] == "~" else 1


def search():
    best = {START: 0}
    parent = {START: None}
    frontier = [(0, START)]
    expanded = []
    while frontier:
        g, cell = heappop(frontier)
        if g > best[cell]:
            continue
        expanded.append(cell)
        if cell == GOAL:
            break
        for nxt in neighbours(cell):
            new = g + cost(nxt)
            if nxt not in best or new < best[nxt]:
                best[nxt] = new
                parent[nxt] = cell
                heappush(frontier, (new, nxt))
    return parent, expanded


def walk_back(parent):
    path, cell = [], GOAL
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return path[::-1]


def show(path, expanded):
    grid = [list(row) for row in MAZE]
    for r, c in expanded:
        grid[r][c] = "."
    for r, c in path:
        grid[r][c] = "*" if MAZE[r][c] != "~" else "%"
    print("\n".join("".join(row) for row in grid))


START, GOAL = find("S"), find("G")
parent, expanded = search()
path = walk_back(parent)
show(path, expanded)
print("steps:", len(path) - 1, " cost:", sum(cost(cell) for cell in path[1:]), " expanded:", len(expanded))
