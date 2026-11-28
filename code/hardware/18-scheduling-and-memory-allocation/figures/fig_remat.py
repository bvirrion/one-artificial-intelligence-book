"""Writes figdata/hardware/18-scheduling-and-memory-allocation/remat.csv: for s04's 16 blocks,
the peak (in block outputs S) and the recomputed share of the step for segments of k = 1 to
16 blocks, and for keeping everything (k = 0). Exact: counted on the graph."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from chain import UP, S, every, extra_flops, training_step  # noqa: E402
from liveness import peak  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/18-scheduling-and-memory-allocation"
OUT.mkdir(parents=True, exist_ok=True)
N, rows = 16, []
for k in range(N + 1):
    graph, order = training_step(N, every(k, N) if k else ())
    label = k if k in (0, 1, 2, 3, 4, 8, 16) else "{}"         # the others crowd at the top
    rows.append(f"{k},{peak(graph, order) / S:.0f},{100 * extra_flops(graph) / (N * 6 * UP):.2f},"
                f"{label}")
(OUT / "remat.csv").write_text("k,peak,recomputed,label\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} plans written")
