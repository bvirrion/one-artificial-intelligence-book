"""Exercise 1: what each day of joining did to the count of proceedings, from step 3's rule."""
from datetime import date, timedelta

from common import step

s = step("s03_proceedings.py")
days = sorted({r["joined"] for r in s["complaints"] if r["joined"]})
for d in days:
    day = date.fromisoformat(d)
    before, after = s["proceedings"](day - timedelta(days=1)), s["proceedings"](day)
    moved = [r["id"] for r in s["complaints"] if r["joined"] == d]
    target = {r["into"] for r in s["complaints"] if r["joined"] == d}
    print(f"{d}  {len(moved):2d} complaint(s) into {', '.join(sorted(target)):8}"
          f"  proceedings {len(before):2d} -> {len(after):2d}")
