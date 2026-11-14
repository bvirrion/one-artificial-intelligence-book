"""Success and time a run, with and without the wait rule, in four kinds of run (from s09)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from grounder import train  # noqa: E402
from s09_wait import SCALE, compare  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
KINDS = {(False, False): "calm", (True, False): "banner", (False, True): "dialog",
         (True, True): "both"}

if __name__ == "__main__":
    rows = compare(train(SCALE))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "wait.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "n", "ok_without", "ok_with", "s_without", "s_with"])
        for i in range(0, len(rows), 2):
            (b, g, _, ok0, s0, _), (_, _, _, ok1, s1, _) = rows[i], rows[i + 1]
            w.writerow([KINDS[b, g], i // 2,
                        f"{ok0:.2f}", f"{ok1:.2f}", f"{s0:.2f}", f"{s1:.2f}"])
