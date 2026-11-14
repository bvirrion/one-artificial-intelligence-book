from collections import Counter

from gate import GOLDEN, golden, released
from lab import harness as h

suite = golden()
print(f"golden set: {len(suite.items)} items, fingerprint {suite.fingerprint()}")
print("items per family:", sorted(Counter(it.meta["family"] for it in suite.items).values()))
print(f"recording of the released version: {GOLDEN.name}, id {released().id}")
res = h.run(suite, released())  # replayed: the released model is not run
print(res.table(by="family"))
