"""Writes figdata/hardware/22-topology-and-collective-cost/sizes.csv: ring and tree
all-reduce times over 64 hosts against the message size, from s01's model (alpha 5 us,
100 GB/s) and from lab.netsim on s07's 4:1 tree with the ring laid out at random. Counted."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from algos import ring, tree  # noqa: E402
from s01_recall import ring as ring_model  # noqa: E402
from s01_recall import tree as tree_model  # noqa: E402
from s07_model_vs_sim import ALPHA, B, P, networks  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/22-topology-and-collective-cost"
OUT.mkdir(parents=True, exist_ok=True)
net, order, route = networks()["4:1, random"]
lines = []
for e in range(10, 31, 2):
    n = 2.0**e
    lines.append(f"{int(n)},{1e3 * ring_model(P, n, ALPHA, 1 / B):.6f},{1e3 * tree_model(P, n, ALPHA, 1 / B):.6f},"
                 f"{1e3 * ring(net, order, n, route)[0]:.6f},{1e3 * tree(net, order, n, route):.6f}")
(OUT / "sizes.csv").write_text("n,ringmodel,treemodel,ringsim,treesim\n" + "\n".join(lines) + "\n",
                               encoding="utf8")
print(f"{len(lines)} sizes written")
