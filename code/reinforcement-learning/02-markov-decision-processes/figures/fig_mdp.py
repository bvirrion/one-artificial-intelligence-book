"""Write the chapter's chart data: best-policy arrows, value against the discount, and the histogram of returns."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
f = {}
exec((HERE / "steps" / "s11_two_prizes.py").read_text(encoding="utf8").split('\nprint("gamma     near')[0], f)


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def best_policy(gamma, slip=0.1):
    """Value iteration, which chapter 3 builds. Here it only draws the arrows."""
    P, r = f["arrays"](slip)
    v = np.zeros(25)
    for _ in range(5000):
        v = (r + gamma * P @ v).max(axis=1)
    return (r + gamma * P @ v).argmax(axis=1)


def arrows():
    rows = []
    for name, gamma in (("low", 0.9), ("high", 0.99)):
        policy = best_policy(gamma)
        for s in range(25):
            if s in f["PRIZES"]:
                continue
            row, col = divmod(s, 5)
            dr, dc = f["MOVES"][policy[s]]
            rows.append((name, float(col) + 0.5 - 0.3 * dc, 4.5 - row + 0.3 * dr, 0.6 * dc, -0.6 * dr))
    table("arrows_low.csv", ["x", "y", "u", "v"], [x[1:] for x in rows if x[0] == "low"])
    table("arrows_high.csv", ["x", "y", "u", "v"], [x[1:] for x in rows if x[0] == "high"])


def against_gamma():
    rows = []
    for gamma in np.linspace(0.80, 0.999, 60):
        near0, far0 = f["values_at"](0.0, gamma)
        near1, far1 = f["values_at"](0.1, gamma)
        rows.append((float(gamma), float(near0), float(far0), float(near1), float(far1)))
    table("against_gamma.csv", ["gamma", "near", "far", "near_slip", "far_slip"], rows)


def histogram():
    env, policy = f["Grid"](0.1), f["to_far"]()
    env.reset(1)
    returns = np.array([f["discounted_return"]([x[2] for x in f["episode"](env, lambda s: policy[s])], 0.9)
                        for _ in range(10_000)])
    values, counts = np.unique(np.round(returns, 3), return_counts=True)
    table("returns.csv", ["g", "episodes"], [(float(v), int(c)) for v, c in zip(values, counts, strict=True)])


OUT.mkdir(parents=True, exist_ok=True)
arrows()
against_gamma()
histogram()
