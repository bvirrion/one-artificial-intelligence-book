"""How often each code is used on test images, sorted, for the four variants (log scale)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s05_train import fashion  # noqa: E402
from s06_collapse import counts  # noqa: E402
from s10_compare import variants  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
x = fashion()[1]
sorted_counts = {name: counts(model, x).sort(descending=True).values.tolist()
                 for name, (model, _) in variants().items()}
OUT.mkdir(parents=True, exist_ok=True)
names = list(sorted_counts)
rows = ["rank,plain,kmeans,ema,reset"]
for r in range(512):
    # zero counts are written as nan: a log axis cannot show them, and the line simply stops
    rows.append(f"{r + 1}," + ",".join(str(sorted_counts[n][r] or "nan") for n in names))
(OUT / "usage.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
