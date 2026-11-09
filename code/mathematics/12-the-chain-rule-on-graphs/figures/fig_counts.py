"""Write the chapter's chart data: node visits for all slopes, by each method, as the number of inputs grows."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name

spec = importlib.util.spec_from_file_location("counts", HERE / "steps" / "s12_counts.py")
counts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(counts)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "counts.csv", "w", encoding="utf8") as f:
    f.write("n,differences,forward,backward\n")
    for n in (1, 3, 10, 30, 100, 300, 1000):
        f.write("{},{},{},{}\n".format(n, *counts.counted(n)))
