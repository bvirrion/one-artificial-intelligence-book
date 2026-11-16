"""The beta sweep of s09_active, as printed: reconstruction against KL, into a CSV."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
lines = (HERE / "outputs/s09_active.txt").read_text(encoding="utf8").splitlines()[2:]
rows = ["beta,rec,kl,elbo,active"] + [",".join(line.split()[i] for i in (0, 1, 2, 3, 6))
                                      for line in lines]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "beta.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
