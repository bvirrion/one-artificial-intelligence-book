"""Exercise 8: the most ranks that can restart at once with no storm, from s10's simulator, against T / (M s)."""
import ast
from pathlib import Path


def s10():
    """s10's definitions, without its printing loop."""
    tree = ast.parse((Path(__file__).parents[1] / "steps" / "s10_storm.py").read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if not isinstance(n, ast.Expr | ast.For)]
    space = {}
    exec(compile(tree, "s10_storm.py", "exec"), space)
    return space


space = s10()
print("opens per rank   timeout, s   most ranks with no restart   T / (M s)")
for opens, timeout in ((50, 8.0), (50, 4.0), (200, 8.0)):
    low, high = 1, 4000  # all done with no restart at `low`; not at `high`
    while high - low > 1:
        mid = (low + high) // 2
        done, restarts, _, _ = space["restart"](mid, opens, timeout, horizon=3 * timeout)
        low, high = (mid, high) if restarts == 0 else (low, mid)
    print(f"{opens:14d}   {timeout:10.0f}   {low:26,d}   {timeout / (opens * space['OPEN_S']):9,.0f}")
