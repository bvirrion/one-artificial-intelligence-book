"""Chart data: weighted A* on the 100 mazes of the table, cost ratio and cells expanded against the weight."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
spec = importlib.util.spec_from_file_location("weighted", HERE / "steps" / "s11_weighted.py")
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)

OUT.mkdir(parents=True, exist_ok=True)
optimal = [table.best_first(*m, 0)[0] for m in table.MAZES]
with open(OUT / "weights.csv", "w", encoding="utf8") as f:
    f.write("weight,expanded,mean_ratio,worst_ratio,bound\n")
    for w in (1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 7, 10):
        runs = [table.best_first(*m, w) for m in table.MAZES]
        ratios = [total / opt for (total, _), opt in zip(runs, optimal, strict=True)]
        f.write(f"{w},{sum(n for _, n in runs) / 100:.1f},{sum(ratios) / 100:.4f},{max(ratios):.4f},{w}\n")
