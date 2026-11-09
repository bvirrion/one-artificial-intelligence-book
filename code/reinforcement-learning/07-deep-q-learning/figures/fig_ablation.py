"""Bands of the 2 x 2 ablation, read from the captured output of s08."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = {}
for line in (HERE / "outputs/s08_ablation.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) > 10 and parts[2] in ("lowest", "median", "highest"):
        rows[parts[0][0] + parts[1][0], parts[2]] = parts[3:]
with (OUT / "ablation.csv").open("w") as f:
    keys = [f"{k}{n}" for k in ("TT", "TF", "FT", "FF") for n in ("lo", "me", "hi")]
    f.write("moves," + ",".join(keys) + "\n")
    for i in range(15):
        cells = [rows[k, n][i] for k in ("TT", "TF", "FT", "FF") for n in ("lowest", "median", "highest")]
        f.write(f"{(i + 1) * 1000}," + ",".join(cells) + "\n")
