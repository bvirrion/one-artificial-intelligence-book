"""The table of s06_sweep, as printed, into a CSV for the two charts."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
rows = [line.split() for line in (HERE / "outputs/s06_sweep.txt").read_text(encoding="utf8").splitlines()[2:]]
lines = ["k,pca_error,ae_error,pca_probe,ae_probe"] + [",".join(row) for row in rows]
(OUT / "sweep.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
