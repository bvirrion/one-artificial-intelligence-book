"""Writes figdata/hardware/25-chip-design-for-ml-engineers/placement.csv from s10's captured
output: the wirelength of each placer, in s10's order. Counted; reads only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/25-chip-design-for-ml-engineers"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s10_placement.txt").read_text(encoding="utf8")
rows = re.findall(r"^(random|greedy|simulated annealing)\b.*?HPWL +([\d.]+)", text, re.M)
lines = [f"{i},{name},{w}" for i, (name, w) in enumerate(rows)]
(OUT / "placement.csv").write_text("x,placer,hpwl\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} placers written")
