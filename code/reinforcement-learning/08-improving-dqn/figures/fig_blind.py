"""Updates to learn the Blind Cliffwalk, uniform against proportional, from s08's output."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = [line.split() for line in (HERE / "outputs/s08_blind_cliffwalk.txt").read_text().splitlines()[3:-1]]
lines = ["n,stored,uniform,proportional"] + [",".join(r[:4]) for r in rows]
(OUT / "blind.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
