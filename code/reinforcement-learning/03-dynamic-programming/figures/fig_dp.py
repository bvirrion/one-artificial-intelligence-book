"""Write the chapter's chart data: values after some sweeps, errors, sweeps against gamma, the policy-stable point."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
f = {}
exec((HERE / "steps" / "s06_value_iteration.py").read_text(encoding="utf8").split("\nP, r = arrays()")[0], f)
P, r = f["arrays"]()
AGAIN = P.copy()
for prize in f["PRIZES"]:
    AGAIN[prize, :, f["START"]] = 1.0


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) for row in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def sweep(M, gamma, v):
    return (r + gamma * M @ v).max(axis=1)


def heat():
    v, rows = np.zeros(25), []
    for k in range(1, 21):
        v = sweep(P, 0.99, v)
        if k in (1, 5, 20):
            for s in range(25):
                row, col = divmod(s, 5)
                rows.append((k, col, 4 - row, float(v[s])))
    rows.sort(key=lambda x: (x[0], x[2], x[1]))
    for k in (1, 5, 20):
        table(f"heat{k}.csv", ["x", "y", "v"], [x[1:] for x in rows if x[0] == k])


def errors():
    columns = {}
    for name, M, gamma in (("ending", P, 0.99), ("low", AGAIN, 0.9), ("high", AGAIN, 0.99)):
        star = np.zeros(25)
        for _ in range(int(60 / (1 - gamma))):
            star = sweep(M, gamma, star)
        v, out = np.zeros(25), []
        for _ in range(120):
            v = sweep(M, gamma, v)
            out.append(float(np.abs(v - star).max()))
        columns[name] = out
    table("errors.csv", ["sweep", "ending", "low", "high", "slope_low", "slope_high"],
          [(k + 1, max(columns["ending"][k], 1e-16), max(columns["low"][k], 1e-16), columns["high"][k],
            float(columns["low"][0] * 0.9**k), float(columns["high"][0] * 0.99**k)) for k in range(120)])


def sweeps_against_gamma():
    rows = []
    for gamma in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999):
        v, first, count, change = np.zeros(25), None, 0, 1.0
        while change >= 1e-8:
            new = sweep(AGAIN, gamma, v)
            change = float(np.abs(new - v).max())
            first = change if first is None else first
            v, count = new, count + 1
        rows.append((float(gamma), 1 / (1 - gamma), count, float(np.log(first / 1e-8) / np.log(1 / gamma))))
    table("sweeps.csv", ["gamma", "horizon", "sweeps", "predicted"], rows)


def stable():
    v, policy, rows = np.zeros(25), [], []
    for _ in range(40):
        v = sweep(P, 0.99, v)
        policy.append((r + 0.99 * P @ v).argmax(axis=1))
    star, last = v, policy[-1]
    v = np.zeros(25)
    for k in range(40):
        v = sweep(P, 0.99, v)
        rows.append((k + 1, max(float(np.abs(v - star).max()), 1e-16), int((policy[k] != last).sum())))
    table("stable.csv", ["sweep", "error", "wrong"], rows)


OUT.mkdir(parents=True, exist_ok=True)
heat()
errors()
sweeps_against_gamma()
stable()
