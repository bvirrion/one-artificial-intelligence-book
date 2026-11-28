"""Writes figdata/hardware/28-project-a-performance-model/comm.csv: each test point's error
against its number of GPUs, for the model and for the mutant without communication, each
fitted on the development set."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from acceptance import fit  # noqa: E402
from points import dev, test  # noqa: E402
from throughput import error  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/28-project-a-performance-model"
OUT.mkdir(parents=True, exist_ok=True)
full, bare = fit(dev), fit(dev, comm=False)
rows = [f"{x.n},{100 * error(x, *full):.1f},{100 * error(x, *bare, False):.1f},{x.paper}"
        for x in test]
(OUT / "comm.csv").write_text("gpus,with,without,paper\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} points written")
