"""Write the chart data: compute and wait per rank, healthy and with rank 2 slow (laptop, injected); the mean step
time against the number of workers, by tail (simulated); and the effect of one flipped bit, by position, in a
gradient and in a weight, for two seeds (injected). About eight minutes."""
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from faulty import run  # noqa: E402

PORT = 29790


def ranks():
    rows = ["rank,compute,wait,slowcompute,slowwait"]
    healthy, _ = run(PORT)
    slow, _ = run(PORT, slow=2)
    for r in range(4):
        cells = [statistics.median(logs[r][k]) * 1000 for logs in (healthy, slow) for k in ("compute", "wait")]
        rows.append(f"{r}," + ",".join(f"{c:.3f}" for c in cells))
    return rows


def max_of_n():
    rng = np.random.default_rng(0)
    tails = {"light": lambda size: rng.exponential(0.05, size), "heavy": lambda size: 0.05 * rng.pareto(2.5, size),
             "stall": lambda size: np.where(rng.random(size) < 1e-3, 1.0, 0.0)}
    rows = ["workers,light,heavy,stall"]
    for i in range(17):  # 1 to 10,000, four points a decade
        n = round(10 ** (i / 4))
        trials = max(200, 200000 // n)
        means = [np.mean([1 + f(n).max() for _ in range(trials)]) for f in tails.values()]
        rows.append(f"{n}," + ",".join(f"{m:.4f}" for m in means))
    return rows


BITS = (31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 19, 16, 12, 8, 4, 0)


def flips():
    """One column per run kind: grad1 is a flip in a gradient with seed 1, and so on. A distance that is not finite
    is written as 1 and marked in the nan columns; a distance of exactly 0 is written as 1e-9, the chart's floor."""
    cells = {}
    for seed in (1, 2):
        twin = run(PORT, seed=seed)[0][0]["flat"]
        for where in ("grad", "weight"):
            for bit in BITS:
                flat = run(PORT, seed=seed, flip=(2, 300, bit, where))[0][0]["flat"]
                d = np.linalg.norm(flat - twin) / np.linalg.norm(twin)
                cells[where, seed, bit] = (1.0, 1) if not np.isfinite(d) else (max(d, 1e-9), 0)
    kinds = [(w, s) for w in ("grad", "weight") for s in (1, 2)]
    rows = ["bit," + ",".join(f"{w}{s}" for w, s in kinds) + "," + ",".join(f"nan{w}{s}" for w, s in kinds)]
    for bit in BITS:
        rows.append(f"{bit}," + ",".join(f"{cells[k + (bit,)][0]:.3e}" for k in kinds) + ","
                    + ",".join(str(cells[k + (bit,)][1]) for k in kinds))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (("ranks", ranks), ("maxofn", max_of_n), ("flips", flips)):
        (OUT / f"{name}.csv").write_text("\n".join(make()) + "\n")
        print("wrote", name)
