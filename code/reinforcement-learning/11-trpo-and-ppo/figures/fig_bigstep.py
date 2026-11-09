"""Mean episode length before the large step, just after it, and 25 batches later, per seed, from s01's output."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs/s01_big_step.txt").read_text(encoding="utf8").splitlines()[2:]
rows = ["seed,before,kl,after,later"] + [",".join(line.split()) for line in lines]
(OUT / "bigstep.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
