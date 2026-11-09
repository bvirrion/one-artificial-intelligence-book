"""Write the chapter's chart data: the two learned paths, the online returns, test returns and errors."""
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name
f = {}
exec((HERE / "steps" / "s06_hundred_runs.py").read_text(encoding="utf8").split('\n\nprint("method')[0], f)
RUNS, EPISODES, BLOCK = 100, 500, 10


def table(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in row) for row in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def paths():
    for name, learn in (("sarsa", f["sarsa"]), ("q", f["q_learning"])):
        q, _ = learn(random.Random(0))
        rows = [(float(s % 12), float(s // 12)) for s in f["path_of"](q)]
        table(f"path_{name}.csv", ["col", "row"], rows)


def online():
    columns = {}
    for name, learn in (("sarsa", f["sarsa"]), ("q", f["q_learning"])):
        runs = [learn(random.Random(seed))[1] for seed in range(RUNS)]
        blocks = [[sum(r[i : i + BLOCK]) / BLOCK for r in runs] for i in range(0, EPISODES, BLOCK)]
        columns[name] = [sorted(b) for b in blocks]
    rows = []
    for i in range(EPISODES // BLOCK):
        row = [(i + 1) * BLOCK]
        for name in ("sarsa", "q"):
            b = columns[name][i]
            row += [b[25], b[50], b[75]]
        rows.append(tuple(row))
    table("online.csv", ["episode", "sarsa_low", "sarsa", "sarsa_high", "q_low", "q", "q_high"], rows)


def tests():
    lines = (HERE / "outputs" / "s07_epsilon.txt").read_text(encoding="utf8").splitlines()[2:]
    table("epsilon.csv", ["eps", "sarsa_online", "sarsa_test", "q_online", "q_test"],
          [tuple(float(x) for x in line.split()) for line in lines])


def errors():
    lines = (HERE / "outputs" / "s09_conditions.txt").read_text(encoding="utf8").splitlines()
    sweeps = [int(x) for x in lines[2].split()[1:]]
    rows = {line[:16].strip(): [float(x) for x in line[16:].split()] for line in lines[3:]}
    names = {"0.1 constant": "constant", "1/n^0.7": "poly", "1/n": "harmonic", "1/n^2": "square"}
    table("errors.csv", ["sweep", *names.values()], [(n, *(rows[k][i] for k in names)) for i, n in enumerate(sweeps)])


OUT.mkdir(parents=True, exist_ok=True)
paths()
online()
tests()
errors()
