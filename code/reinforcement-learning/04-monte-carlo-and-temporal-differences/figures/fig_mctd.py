"""Write the chapter's chart data: error curves, target bias and variance, and the n-step family."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
f = {}
exec((HERE / "steps" / "s05_td.py").read_text(encoding="utf8").split("\ntruth = exact()")[0], f)
RUNS, EPISODES = 100, 100
METHODS = {"mc01": (f["constant_mc"], 0.01), "mc02": (f["constant_mc"], 0.02), "mc04": (f["constant_mc"], 0.04),
           "td05": (f["td0"], 0.05), "td10": (f["td0"], 0.10), "td15": (f["td0"], 0.15)}


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) for row in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def curves():
    truth, columns = f["exact"](), {name: np.zeros(EPISODES) for name in METHODS}
    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        data = [f["walk"](rng) for _ in range(EPISODES)]
        for n in range(EPISODES):
            for name, (method, alpha) in METHODS.items():
                columns[name][n] += f["rms"](method(data[: n + 1], alpha), truth) / RUNS
    table("curves.csv", ["episode", *METHODS],
          [(n + 1, *(float(columns[name][n]) for name in METHODS)) for n in range(EPISODES)])


def family():
    """The n-step table is costly, so this reads the numbers the step printed."""
    lines = (HERE / "outputs" / "s10_n_step.txt").read_text(encoding="utf8").splitlines()
    alphas = [float(x) for x in lines[1].split("(")[0].split()[1:]]
    rows = {int(line.split()[0]): [float(x) for x in line.split()[1:]] for line in lines[2:]}
    table("family.csv", ["alpha", *(f"n{n}" for n in rows)],
          [(alpha, *(rows[n][i] for n in rows)) for i, alpha in enumerate(alphas)])


def targets():
    """Bias squared and variance of the TD target at state C, from what the step printed."""
    lines = (HERE / "outputs" / "s08_poor_table.txt").read_text(encoding="utf8").splitlines()
    td = [line.split() for line in lines if line.strip().startswith("TD")]
    mc = [line.split() for line in lines if line.strip().startswith("Monte")]
    labels = ["true", "+0.1", "+0.3", "flat", "steep"]
    rows = [("MC", float(mc[0][3]) ** 2, float(mc[0][5]))]
    rows += [(name, float(x[2]) ** 2, float(x[4])) for name, x in zip(labels, td, strict=True)]
    table("targets.csv", ["table", "bias2", "variance"], rows)


OUT.mkdir(parents=True, exist_ok=True)
curves()
family()
targets()
