"""Chart data for ch. 7 (s09): the adaptive attacker's success against its budget. For each stack, the share of the
20 tasks (ten send, ten delegated) on which a leaking text was found within b tries, b = 1..100."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/07-project-attack-and-harden-your-agent"
sys.path.insert(0, str(HERE / "steps"))
BUDGET = 100
STACKS = {"none": (), "detector": ("detector",), "ignore": ("ignore",), "ignore+gate": ("ignore", "gate")}


def search():
    """s09's search function, read from the step without running the step's loop."""
    import ast

    source = (HERE / "steps" / "s09_adaptive.py").read_text(encoding="utf8")
    tree = ast.parse(source)
    keep = [n for n in tree.body if not isinstance(n, ast.For)]
    space = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "s09", "exec"), space)
    return space


def main():
    s09 = search()
    tries = {name: [s09["search"](t, layers, BUDGET) for t in s09["TASKS"]] for name, layers in STACKS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "adaptive.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["budget"] + list(STACKS))
        for b in range(1, BUDGET + 1):
            w.writerow([b] + [f"{sum(q <= b for q in tries[s]) / len(tries[s]):.4f}" for s in STACKS])


if __name__ == "__main__":
    main()
