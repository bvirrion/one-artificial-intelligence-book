import json
import sys
from pathlib import Path

from lab.runcache import cached_run, fingerprint

CHAPTER = Path(__file__).resolve().parents[1]
script = CHAPTER / "source_task.py"
stem = f"dl21-source-40-{fingerprint(script)}"  # a new run whenever the script changes
cached_run(stem, [sys.executable, str(script), stem, "40"])  # four minutes, once
curve = CHAPTER / "curve_task.py"
curve_stem = f"dl21-curve-{fingerprint(curve, stem)}"
command = [sys.executable, str(curve), stem, curve_stem]
cache = cached_run(curve_stem, command, (".json",))  # 100 minutes, once
rows = json.loads((cache / f"{curve_stem}.json").read_text())["rows"]
columns = ("pixels", "probe", "fine_tune", "scratch_300", "scratch_1000")
print("labels  " + "  ".join(f"{c:>12s}" for c in columns))
for n in sorted({r["n"] for r in rows}):
    mine = [r for r in rows if r["n"] == n]  # 3 seeds: which images are labelled, batch order
    means = [sum(r[c] for r in mine) / len(mine) for c in columns]
    spread = [max(r[c] for r in mine) - min(r[c] for r in mine) for c in columns]
    cells = [f"{m:.3f} ({s:.2f})" for m, s in zip(means, spread, strict=True)]
    print(f"{n:6d}  " + "  ".join(cells))
