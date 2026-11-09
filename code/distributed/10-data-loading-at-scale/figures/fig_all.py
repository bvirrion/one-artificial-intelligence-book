"""Write the chart data: stall against queue depth from the captured s09 output, and the hit rate of s11's caches
against their size, recomputed with s11's own functions (a simulation: nothing is timed)."""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def s11():
    """s11's definitions, without its printing loop."""
    tree = ast.parse((HERE / "steps" / "s11_cache.py").read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": "s11_cache"}
    exec(compile(tree, "s11_cache.py", "exec"), space)
    return space


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s09_prefetch.txt").read_text(encoding="utf8")
    rows = ["depth,position,wait,work,stall"]
    found = re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)%\s+[\d,]+$", text, re.M)
    for position, (depth, wait, work, stall) in enumerate(found):
        rows.append(f"{depth},{position},{wait},{work},{stall}")
    (OUT / "stall.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    space, items = s11(), s11()["ITEMS"]
    rows = ["fraction,lrusame,lrushuffled,pinned"]
    for pc in range(10, 121, 10):
        size = int(pc / 100 * items)
        cells = [space["hit_rate"](space["LRU"](size), False), space["hit_rate"](space["LRU"](size), True),
                 space["hit_rate"](space["Pinned"](size), True)]
        rows.append(f"{pc}," + ",".join(f"{100 * c:.1f}" for c in cells))
    (OUT / "cache.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
