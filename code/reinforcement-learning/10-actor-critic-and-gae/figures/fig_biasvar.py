"""The bias squared and the variance of GAE against lambda, parsed from s03's output."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs/s03_exact.txt").read_text(encoding="utf8").splitlines()[4:]
rows = ["lambda,bias2,variance"] + [",".join(line.split()) for line in lines]
(OUT / "biasvar.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
