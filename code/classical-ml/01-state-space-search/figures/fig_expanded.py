"""Chart data: what uniform-cost search, A* and weight-3 A* expand on the mud maze, cell by cell."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
CODES = {"wall": 0, "free": 1, "mud": 2, "expanded": 3, "expanded mud": 4, "path": 5}


def load(step):
    spec = importlib.util.spec_from_file_location(step, HERE / "steps" / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def code(maze, r, c, path, expanded):
    if (r, c) in path:
        return CODES["path"]
    ch = maze[r][c]
    if ch == "#":
        return CODES["wall"]
    if (r, c) in expanded:
        return CODES["expanded mud"] if ch == "~" else CODES["expanded"]
    return CODES["mud"] if ch == "~" else CODES["free"]


OUT.mkdir(parents=True, exist_ok=True)
for step, name in (("s07_ucs", "uniform"), ("s08_astar", "astar"), ("s10_inflated", "weighted")):
    m = load(step)
    parent, expanded = m.search()
    path = set(m.walk_back(parent))
    seen = set(expanded)
    with open(OUT / f"cells_{name}.csv", "w", encoding="utf8") as f:
        f.write("x,y,v\n")
        for r in range(len(m.MAZE)):
            for c in range(len(m.MAZE[0])):
                f.write(f"{c},{r},{code(m.MAZE, r, c, path, seen)}\n")
