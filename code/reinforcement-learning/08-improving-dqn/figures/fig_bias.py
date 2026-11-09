"""The bias of a max against the number of actions, from s01's output, with sigma/sqrt(pi) for two."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = [line.split() for line in (HERE / "outputs/s01_max_bias.txt").read_text().splitlines()[2:]]
lines = ["actions,bias"] + [f"{r[0]},{r[2]}" for r in rows]
(OUT / "bias.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
