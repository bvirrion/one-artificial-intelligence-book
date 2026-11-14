import contextlib
import io

from runner import run
from world import World

with contextlib.redirect_stdout(io.StringIO()):  # s03 prints its own table on import
    from s03_reactive import reactive

STRATEGIES = {
    "reactive": lambda w, n, s: reactive(w, 3 * n)[0],
    "plan once": lambda w, n, s: run(w, 3 * n)["right"],
    "replan": lambda w, n, s: run(w, 3 * n, replan=True)["right"],
    "replan+check": lambda w, n, s: run(w, 3 * n, replan=True, verify=(0.9, 0.2),
                                        seed=s)["right"],
}


def horizon(ks=(1, 3, 6, 13, 23, 33), runs=200, error=0.02, drift=0.01):
    """{steps: {strategy: share right}} over seeded worlds."""
    return {3 * k + 2: {name: sum(f(World(k, seed=s, error=error, drift=drift), 3 * k + 2, s)
                                  for s in range(runs)) / runs
                        for name, f in STRATEGIES.items()} for k in ks}


if __name__ == "__main__":
    print("error 0.02 a step, a source changes one step in 100; 200 runs a length")
    print("steps  " + "".join(f"{name:>14}" for name in STRATEGIES) + "    0.98^n")
    for n, row in horizon().items():
        cells = "".join(f"{v:14.3f}" for v in row.values())
        print(f"{n:5}  {cells}  {0.98 ** n:8.3f}")
