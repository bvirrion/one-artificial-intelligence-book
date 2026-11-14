"""Weekend problem: a hundred steps, right nine times in ten. The formulas, then the seeded
worlds of the chapter at 101 steps (k = 33), 1,000 runs a line, no drift (so no replanning)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import World  # noqa: E402

N, TARGET, RUNS = 101, 0.9, 1000
need = 1 - TARGET ** (1 / N)  # the largest per-step error that still reaches the target
print(f"Part I: per-step error at most {need:.5f}, success at least {1 - need:.5f}")


def measure(error, recall=0.0, cost=0.0):
    runs = [run(World(33, seed=s, error=error), 1000, verify=(recall, cost),
                seed=s) for s in range(RUNS)]
    right, steps = sum(r["right"] for r in runs) / RUNS, sum(r["steps"] for r in runs) / RUNS
    return f"right {right:.3f}, {steps:.1f} steps"


print(f"  error {need:.5f}: {measure(need)}")
print(f"  error 0.02000: {measure(0.02)}")
recall = 1 - need / 0.02
print(f"Part II: at error 0.02, a check after every step needs recall {recall:.3f}")
for r in (0.9, round(recall, 2), 0.99):
    print(f"  recall {r:4}, cost 0.2: {measure(0.02, r, 0.2)}")
print(f"Part III: checking a share f of steps with recall 1 needs f >= {recall:.3f}; "
      f"with recall 0.9, f >= {recall / 0.9:.3f}")
for f in (0.5, 0.95, 1.0):  # a check on a random share f acts as recall f, cost 0.2 f
    print(f"  f {f:4}, recall 1, cost 0.2: {measure(0.02, f, 0.2 * f)}")
print(f"Part IV: predicted for s07 (41 steps, error 0.05, recall 0.9): {(1 - 0.005) ** 41:.3f};"
      f" for s11 (101 steps, error 0.02, recall 0.9): {(1 - 0.002) ** 101:.3f}")
