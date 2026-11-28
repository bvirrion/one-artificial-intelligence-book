"""Writes figdata/hardware/22-topology-and-collective-cost/orders.csv from s06's captured
output: the ring all-reduce's time on each network for each layout. Counted; reads only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/22-topology-and-collective-cost"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s06_ring_on_tree.txt").read_text(encoding="utf8")
rows = re.findall(r"^ *(\d) spines, (\d:1) +([\d.]+) +([\d.]+) +([\d.]+)$", text, flags=re.M)
lines = [f"{i},{ratio},{rack},{rand},{multi}" for i, (_, ratio, rack, rand, multi) in enumerate(rows)]
(OUT / "orders.csv").write_text("x,network,rack,random,multipath\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} networks written")
