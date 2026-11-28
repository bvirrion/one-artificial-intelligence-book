"""Writes figdata/hardware/16-xla-and-jax/chain.csv from s05's captured output: for each size,
the bytes ratio of XLA's cost analysis (op by op over jit) and the measured time ratio with
its interval. Reads the measured output; times nothing itself."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/16-xla-and-jax"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s05_chain.txt").read_text(encoding="utf8")
sizes = re.findall(r"^([\d,]+) floats: .*?, ([\d.]+) times fewer bytes", text, flags=re.M)
times = re.findall(r"op by op / jit +([\d.]+) \[([\d.]+), ([\d.]+)\]", text)
rows = [f"{n.replace(',', '')},{b},{t},{lo},{hi}" for (n, b), (t, lo, hi) in zip(sizes, times, strict=True)]
(OUT / "chain.csv").write_text("n,bytes,time,lo,hi\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} sizes written")
