"""Write the chapter's chart data: curves for four methods, Beta posteriors, and the hard and easy instances."""
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
SOURCE = (HERE / "steps" / "s13_thompson.py").read_text(encoding="utf8").split("\narms = np.array")[0]
f = {}
exec(SOURCE, f)
METHODS = {"greedy": f["greedy"], "epsilon": f["epsilon_greedy"](0.1), "ucb": f["ucb1"], "thompson": f["thompson"]}


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def testbed():
    rng = np.random.default_rng(1)
    means = rng.uniform(0.0, 1.0, size=(2000, 10))
    best = means.argmax(axis=1)[:, None]
    columns = {}
    for name, choose in METHODS.items():
        chosen, rewards = f["play"](means, choose, 1000, rng)
        columns[name + "_reward"] = rewards.mean(axis=0)
        columns[name + "_best"] = (chosen == best).mean(axis=0)
    picks = list(range(0, 50, 2)) + list(range(50, 1000, 10))
    table("testbed.csv", ["pull"] + list(columns), [[t + 1] + [float(c[t]) for c in columns.values()] for t in picks])


def regret_curves():
    rng = np.random.default_rng(2)
    means = rng.uniform(0.0, 1.0, size=(500, 10))
    picks = np.unique(np.round(np.logspace(0, 4, 60)).astype(int)) - 1
    columns = {}
    for name, choose in METHODS.items():
        chosen, _ = f["play"](means, choose, 10_000, rng)
        total = f["regret"](means, chosen)[:, picks]
        se = total.std(axis=0) / 500**0.5
        columns[name] = total.mean(axis=0)
        columns[name + "_low"] = total.mean(axis=0) - 2 * se
        columns[name + "_high"] = total.mean(axis=0) + 2 * se
    table("regret.csv", ["pull"] + list(columns), [[int(t) + 1] + [float(c[i]) for c in columns.values()]
                                                   for i, t in enumerate(picks)])


def posteriors():
    arms = np.array([[0.4, 0.55, 0.7]])
    grid = np.linspace(0.0, 1.0, 201)
    columns = {}
    for n in (10, 100, 1000):
        chosen, rewards = f["play"](arms, f["thompson"], n, np.random.default_rng(4))
        for a in range(3):
            mask = chosen[0] == a
            wins, pulls = rewards[0][mask].sum(), mask.sum()
            columns[f"n{n}a{a}"] = beta.pdf(grid, 1 + wins, 1 + pulls - wins)
    table("posteriors.csv", ["x"] + list(columns), [[float(x)] + [float(c[i]) for c in columns.values()]
                                                    for i, x in enumerate(grid)])


def hard_easy():
    picks = list(range(9, 1000, 10))
    columns = {}
    rng = np.random.default_rng(3)
    for title, arms in (("easy", [0.9] + [0.1] * 9), ("hard", [0.5] + [0.45] * 9)):
        means = np.tile(arms, (2000, 1))
        for name, choose in METHODS.items():
            chosen, _ = f["play"](means, choose, 1000, rng)
            columns[f"{title}_{name}"] = f["regret"](means, chosen).mean(axis=0)
    table("hard_easy.csv", ["pull"] + list(columns), [[t + 1] + [float(c[t]) for c in columns.values()] for t in picks])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    testbed()
    regret_curves()
    posteriors()
    hard_easy()
