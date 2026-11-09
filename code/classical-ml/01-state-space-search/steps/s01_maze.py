MAZE = [
    "#################################",
    "#                               #",
    "#                               #",
    "#     ##               ##       #",
    "#     ##               ##       #",
    "#S    ##               ##      G#",
    "#                               #",
    "#                               #",
    "#                               #",
    "#                               #",
    "#                               #",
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


START, GOAL = find("S"), find("G")
print("\n".join(MAZE))
print("free cells:", sum(ch != "#" for row in MAZE for ch in row))
print("start", START, "goal", GOAL)
print("neighbours of the start:", list(neighbours(START)))
