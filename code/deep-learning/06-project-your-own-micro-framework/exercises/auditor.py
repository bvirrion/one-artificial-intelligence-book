"""The gradient auditor: each fault against random programs, with one point and with ten."""
import types
from pathlib import Path

import lab.micro
import numpy as np

SOURCE = Path(lab.micro.__file__).read_text(encoding="utf8")
FAULTS = {
    "matmul sign, left": ("(g @ b.T, a.T @ g)", "(-g @ b.T, a.T @ g)"),
    "matmul sign, right": ("(g @ b.T, a.T @ g)", "(g @ b.T, -a.T @ g)"),
    "mul uses b for both": ("unbroadcast(g * a, t)", "unbroadcast(g * b, t)"),
    "exp without e": ("lambda g: (g * e,)", "lambda g: (g,)"),
    "log inverted": ("lambda g: (g / a,)", "lambda g: (g * a,)"),
    "relu passes all": ("lambda g: (g * mask,)", "lambda g: (g,)"),
    "relu passes at zero": ("mask = self.data > 0", "mask = self.data >= 0"),
    "mean forgets n": ("g * np.ones(shape) / n", "g * np.ones(shape)"),
    "t forgets to transpose": ("lambda g: (g.T,)", "lambda g: (g,)"),
    "unbroadcast averages": ("g = g.sum(axis=axis, keepdims=True)", "g = g.mean(axis=axis, keepdims=True)"),
    "unbroadcast leading mean": ("g = g.sum(axis=0)", "g = g.mean(axis=0)"),
    "backward in wrong order": ("for node in reversed(order):", "for node in order:"),
}
PROGRAMS = 400


def build(old=None, new=None):
    m = types.ModuleType("micro")
    exec(SOURCE if old is None else SOURCE.replace(old, new), m.__dict__)
    return m


def random_program(seed):
    """A list of operations on a pool of tensors; every shape is (r, c), or (1, c), or (c,)."""
    rng = np.random.default_rng(seed)
    r, c = rng.integers(2, 5, 2)
    start = rng.normal(size=(r, c))
    other = {"same": rng.normal(size=(r, c)), "row": rng.normal(size=(1, c)), "vector": rng.normal(size=(c,)),
             "matrix": rng.normal(size=(c, c)), "square": rng.normal(size=(r, r))}
    ops = ["add", "mul", "matmul", "t2", "exp", "softlog", "relu", "shared"]
    plan = [rng.choice(ops) for _ in range(rng.integers(1, 7))]
    return start, other, plan, rng.choice(["same", "row", "vector"], size=len(plan))


def run(m, program):
    start, other, plan, kinds = program
    x = m.Tensor(start)
    leaves = {k: m.Tensor(v) for k, v in other.items()}
    y = x
    for op, kind in zip(plan, kinds, strict=True):
        if op == "add":
            y = y + leaves[kind]
        elif op == "mul":
            y = y * leaves[kind]
        elif op == "matmul":
            y = y @ leaves["matrix"]
        elif op == "t2":
            y = (leaves["square"].t() @ y).relu()
        elif op == "exp":
            y = (y * m.Tensor(0.1)).exp()
        elif op == "softlog":
            y = (y.exp() + m.Tensor(1.0)).log()
        elif op == "relu":
            y = y.relu()
        else:
            y = y * y
    y.mean().backward()
    return [x.grad, *[t.grad for t in leaves.values()]]


def differs(a, b):
    return any(not np.allclose(p, q, rtol=0, atol=1e-10, equal_nan=True) for p, q in zip(a, b, strict=True))


clean = build()
programs = [random_program(s) for s in range(PROGRAMS)]
with np.errstate(all="ignore"):
    truth = [run(clean, p) for p in programs]
    caught = {}
    for name, (old, new) in FAULTS.items():
        assert old in SOURCE, name
        m = build(old, new)
        seen = []
        for p, t in zip(programs, truth, strict=True):
            try:
                seen.append(differs(run(m, p), t))
            except Exception:
                seen.append(True)
        caught[name] = np.array(seen)

print(f"{'fault':26s} {'survives one':>13s}  {'of 40 tens':>10s}")
one, ten = [], []
for name, c in sorted(caught.items(), key=lambda kv: kv[1].mean()):
    tens = c.reshape(40, 10).any(axis=1)
    one.append(c.mean())
    ten.append(tens.mean())
    print(f"{name:26s} {1 - c.mean():13.3f}  {40 - tens.sum():10d}")
print(f"mutation score, one point: {np.mean(one):.3f}")
print(f"mutation score, ten points: {np.mean(ten):.3f}")
