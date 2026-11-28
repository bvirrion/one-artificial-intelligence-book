"""Writes figdata/hardware/28-project-a-performance-model/predicted.csv: each published point's
throughput against the model's prediction, f and o fitted on the development set, with the set
and paper it belongs to."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from acceptance import fit  # noqa: E402
from points import POINTS, dev  # noqa: E402
from throughput import predict  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/28-project-a-performance-model"
OUT.mkdir(parents=True, exist_ok=True)
f, o = fit(dev)
rows = [f"{x.X:.0f},{predict(x, f, o):.1f},{'dev' if x in dev else x.paper}" for x in POINTS]
(OUT / "predicted.csv").write_text("published,predicted,group\n" + "\n".join(rows) + "\n",
                                   encoding="utf8")
print(f"{len(rows)} points written")
