"""Chapter 17's chart of attempts: the share of runs whose visible tests pass, and whose hidden
tests pass too, by the number of attempts allowed, for s10's stand-in; 24 bugs x 10 seeds,
up to 20 attempts (attempts.csv)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s10_stop import runs  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rs = runs(attempts=20, seeds=10)
with open(OUT / "attempts.csv", "w", encoding="utf8") as f:
    f.write("attempts,visible,right\n")
    for k in range(0, 21):
        visible = sum(v and n <= k for v, _, n in rs) / len(rs)
        right = sum(h and n <= k for _, h, n in rs) / len(rs)
        f.write(f"{k},{visible:.3f},{right:.3f}\n")
