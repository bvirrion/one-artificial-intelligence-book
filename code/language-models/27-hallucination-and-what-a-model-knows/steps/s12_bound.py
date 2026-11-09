import math
import sys
from collections import Counter
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from claims import claims, verdict, write  # noqa: E402
from harness import model  # noqa: E402
from world import COUNTS, PER_COUNT, people  # noqa: E402

world = people()
table, n = {p.name: p for p in world}, sum(p.count for p in world)
monofacts = sum(p.count == 1 for p in world) / n
print(f"training biographies n = {n:,}; written once: {monofacts:.4f} of them (Good-Turing)")
print(f"the bound's sampling terms: 7/sqrt(n) = {7 / math.sqrt(n):.3f}, "
      f"sqrt(6 ln(600) / n) = {math.sqrt(6 * math.log(600) / n):.3f}")

tok, net = load_tokenizer(), model("world")
texts = write(net, tok, ["\n\n"] * 1000, temperature=1.0, seed=5)
found = [claims(t) for t in texts]
first = [c[0][0] if c else None for c in found]
print(f"\n1,000 biographies sampled at temperature 1 from nothing; {first.count(None)} "
      "state no claim")
print(f"  about someone not in the table: {sum(f not in table for f in first if f) / 1000:.3f}")
wrong = sum(any(verdict(c, table, f) != "supported" for c in cs)
            for cs, f in zip(found, first, strict=True) if f)
print(f"  with a claim the table does not support: {wrong / 1000:.3f}")
drawn = Counter(table[f].count for f in first if f in table)
print("count  share of training  share of samples")
for k in COUNTS:
    print(f"{k:5d} {k * PER_COUNT / n:17.3f} {drawn[k] / 1000:17.3f}")
