"""Exercise: the order of a set of three layer names under PYTHONHASHSEED 0 to 15, one process each."""
import os
import subprocess
import sys
from collections import Counter

orders = {}
for seed in range(16):
    out = subprocess.run([sys.executable, "-c", "print(','.join({'first', 'second', 'third'}))"], capture_output=True,
                         text=True, check=True, env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout.strip()
    orders[seed] = out
    print(f"PYTHONHASHSEED={seed:2d}: {out}")
counts = Counter(orders.values())
print(f"{len(counts)} different orders; the most common appears {max(counts.values())} times in 16")
