"""Writes figdata/hardware/21-interconnects/incast.csv: s10's star network, 1 to 16 senders
of 64 MB each into one 400 Gb/s link, with a 4 kB message sent at the same time; netsim's
completion times, and the wait of the 4 kB message behind one first-in, first-out queue.
Counted, not measured."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.netsim import Flow, simulate  # noqa: E402
from s10_incast import LINK, SHARD, SMALL, star  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/21-interconnects"
OUT.mkdir(parents=True, exist_ok=True)
lines = []
for n in range(1, 17):
    r = simulate(star(n), [Flow(f"h{i}", "r", SHARD) for i in range(n)] + [Flow(f"h{n}", "r", SMALL)])
    fifo = (n - 1) * SHARD / LINK
    lines.append(f"{n},{1e3 * r.time:.4f},{1e6 * r.finish[f'f{n}']:.4f},{1e3 * fifo:.4f}")
(OUT / "incast.csv").write_text("senders,all_ms,small_us,fifo_ms\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} rows written")
