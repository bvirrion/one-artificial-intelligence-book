"""Exercise 4: step 4's choice for every budget from 100 to 1,000 KiB, printed where the choice changes."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s04_bits.py"), run_name="exercise")
table, last = st["options"](), None
for kib in range(100, 1001, 10):
    choice = st["best"](table, kib * 1024)
    if choice != last:
        tier, bits, size, loss = choice
        print(f"from {kib:5,} KiB: {tier} at {bits} bits, {size:,} bytes, loss {loss:.3f}")
        last = choice
