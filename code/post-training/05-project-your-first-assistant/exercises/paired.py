"""Exercise 8: full fine-tuning against the adapter, row by row, with a paired bootstrap over the same items."""
import numpy as np
from lab.assistant import ROWS, acceptance, assistant

items = {a: acceptance(assistant("base", adapter=a)[0], assistant("base")[1], keep_items=True)["items"]
         for a in ("none", "lora")}
rng = np.random.default_rng(0)
print(f"{'row':<28} {'full':>5} {'lora':>5} {'diff':>6} {'paired 95%':>16} {'unpaired 95%':>16}")
for name, key, _, _ in ROWS:
    a, b = np.array(items["none"][key], float), np.array(items["lora"][key], float)
    draws, other = rng.integers(0, len(a), (2000, len(a))), rng.integers(0, len(a), (2000, len(a)))
    paired = np.sort((a[draws] - b[draws]).mean(axis=1))
    apart = np.sort(a[draws].mean(axis=1) - b[other].mean(axis=1))
    print(f"{name:<28} {a.mean():5.2f} {b.mean():5.2f} {a.mean() - b.mean():+6.2f}"
          f"   [{paired[50]:+.2f}, {paired[1949]:+.2f}]   [{apart[50]:+.2f}, {apart[1949]:+.2f}]")
