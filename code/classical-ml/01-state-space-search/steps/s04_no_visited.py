import sys

ONE_WAY = [
    "#########",
    "#S  #  G#",
    "# # # # #",
    "# #   # #",
    "#########",
]
WITH_A_LOOP = [
    "########",
    "#S    G#",
    "# ### ##",
    "#     ##",
    "########",
]
MAZE = WITH_A_LOOP if "loop" in sys.argv else ONE_WAY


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


def search():
    frontier = [(START, None)]
    expanded = 0
    while frontier:
        cell, came_from = frontier.pop()
        expanded += 1
        if expanded in (10, 100, 1000, 10_000, 100_000):
            print("expanded", expanded, " frontier", len(frontier), flush=True)
        if cell == GOAL:
            return expanded
        for nxt in neighbours(cell):
            if nxt != came_from:
                frontier.append((nxt, cell))
    return None


START, GOAL = find("S"), find("G")
print("reached the goal after", search(), "expansions")
