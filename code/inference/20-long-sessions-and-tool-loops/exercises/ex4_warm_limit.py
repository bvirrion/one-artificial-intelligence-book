"""Exercise 4: keep warm with at most `limit` refreshes per pause: the input bill and the misses left."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s06_keep_warm.py"), run_name="exercise")
groups = st["by_session"](st["sessions"]("agent", 1000))
none = sum(r.prompt for s in groups for r in s)
for limit in (0, 1, 2, 4, 8, 11, 12, 16, 24):
    bills = [st["keep_warm"](s, limit=limit) for s in groups]
    misses = sum(not h for b, s in zip(bills, groups, strict=True) for (_, h), r in zip(b, s, strict=True) if r.k)
    print(f"at most {limit:2} refreshes: input bill {sum(c for b in bills for c, _ in b) / none:6.2%},"
          f" misses {misses:4}")
