"""RMS error of the sampled gradient against the number of pulls, from s02's output."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs/s02_samples.txt").read_text(encoding="utf8").splitlines()[3:]
rows = ["pulls,rms,line"]
for line in lines:
    pulls, rms = int(line.split()[0]), float(line.split()[-2])
    rows.append(f"{pulls},{rms},{0.959 / pulls**0.5:.4f}")
(OUT / "estimate.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
