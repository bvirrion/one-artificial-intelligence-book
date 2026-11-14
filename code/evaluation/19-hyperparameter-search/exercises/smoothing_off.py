"""Exercise 8: the method's chosen setting with its smoothing switched off, on seeds 1-10:
how much of the method's lead is the smoothing, and how much the rest of the setting?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from search import final, pool, run  # noqa: E402

chosen = max(pool(method=True)[:60], key=final)
plain = {**chosen, "smooth": 0.0}
base = max(pool(method=False)[:60], key=final)
seeds = range(1, 11)
for part in ("validation", "test"):
    key = "curve" if part == "validation" else "test"

    def get(c, s, key=key):
        out = run(c, s)[key]
        return out[27] if key == "curve" else out

    for name, a, b in (("smoothing on - off", chosen, plain),
                       ("off - baseline", plain, base)):
        iv = paired_diff([get(a, s) for s in seeds], [get(b, s) for s in seeds]).interval
        print(f"{part:<11}{name:<19}{100 * iv.estimate:+.2f} "
              f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points")
