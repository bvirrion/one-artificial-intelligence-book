"""Exercise 8: the share of rulings for defendants, counted per ruling, per proceeding, and per
proceeding on the training question alone."""
from collections import Counter, defaultdict

from common import step

s = step("s04_rulings.py")
rulings, proceeding = s["rulings"], s["proceeding"]
per_ruling = sum(r["for"] == "defendant" for r in rulings) / len(rulings)
sides = defaultdict(Counter)
for r in rulings:
    sides[proceeding[r["case"]]][r["for"]] += 1
lean = {p: "defendant" if c["defendant"] > c["plaintiff"] + c["mixed"] else
        "plaintiff" if c["plaintiff"] > c["defendant"] + c["mixed"] else "split" for p, c in sides.items()}
print(f"per ruling:     {per_ruling:.3f} for defendants ({len(rulings)} rulings)")
print(f"per proceeding: {Counter(lean.values())} ({len(lean)} proceedings)")
for p, c in sorted(sides.items()):
    print(f"  {p:10} defendant {c['defendant']}  plaintiff {c['plaintiff']}  mixed {c['mixed']}  -> {lean[p]}")
train = {proceeding[r["case"]]: r["for"] for r in sorted(rulings, key=lambda r: r["date"])
         if r["question"] == "training"}
print(f"training, latest ruling per proceeding: {dict(sorted(train.items()))}")
