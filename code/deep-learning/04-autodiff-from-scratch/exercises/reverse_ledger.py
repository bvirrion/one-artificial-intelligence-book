"""Count the work: a Jacobian by forward sweeps, reverse sweeps and finite differences, on the engine's own graph."""
import contextlib
import io
import runpy
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s11_scalar_cost.py"), run_name="exercise")
Value, order, Backward = ns["Value"], ns["topological_order"], ns["backward"]


def network(xs, m, width=8):
    hidden = []
    for i in range(width):
        total = Value(0.0)
        for j, x in enumerate(xs):
            total = total + x * Value(0.1 * ((i + 1) * (j + 1) % 7 - 3))
        hidden.append(total.tanh())
    outs = []
    for k in range(m):
        total = Value(0.0)
        for i, h in enumerate(hidden):
            total = total + h * Value(0.1 * ((i + 2) * (k + 1) % 5 - 2))
        outs.append(total)
    return outs


print(f"{'n':>5} {'m':>5} {'nodes':>7} {'forward':>10} {'reverse':>10} {'finite diff':>12} {'winner':>8}")
for n, m in ((1, 100), (5, 100), (20, 20), (100, 5), (100, 1), (1000, 1)):
    xs = [Value(0.1 * (j % 5)) for j in range(n)]
    outs = network(xs, m)
    root = Value(0.0)
    for o in outs:
        root = root + o
    nodes = len(order(root))
    forward, reverse, finite = n * nodes, m * nodes, 2 * n * nodes
    winner = "reverse" if reverse < forward else "forward" if forward < reverse else "tie"
    print(f"{n:5d} {m:5d} {nodes:7d} {forward:10d} {reverse:10d} {finite:12d} {winner:>8}")

xs = [Value(0.1 * (j % 5)) for j in range(100)]
outs = network(xs, 5)
root = Value(0.0)
for o in outs:
    root = root + o
reachable = order(root)
Backward(outs[0])
print("one reverse sweep from one output: vjp calls on", sum(n.vjp is not None for n in order(outs[0])),
      "of", sum(n.vjp is not None for n in reachable))
