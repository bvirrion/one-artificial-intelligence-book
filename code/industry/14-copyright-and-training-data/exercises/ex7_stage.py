"""Exercise 7: the rulings by procedural stage and side, and what each stage decides."""
from collections import Counter

from common import step

s = step("s04_rulings.py")
by = Counter((r["stage"], r["for"]) for r in s["rulings"])
for stage in ["pleading", "preliminary injunction", "summary judgment", "trial", "judgment", "appeal"]:
    print(f"{stage:22} for defendant {by[stage, 'defendant']:2d}  for plaintiff"
          f" {by[stage, 'plaintiff']:2d}  mixed {by[stage, 'mixed']:2d}")
