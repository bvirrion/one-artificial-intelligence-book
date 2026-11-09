from collections import deque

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
    parent = {START: None}
    frontier = deque([START])
    expanded = []
    while frontier:
        cell = frontier.popleft()
        expanded.append(cell)
        if cell == GOAL:
            break
        for nxt in neighbours(cell):
            if nxt not in parent:
                parent[nxt] = cell
                frontier.append(nxt)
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
