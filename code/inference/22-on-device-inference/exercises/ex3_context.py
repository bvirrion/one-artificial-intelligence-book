"""Exercise 3: step 5's longest context with 3-bit weights, and with a runtime of 1 GiB instead of 0.5."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s05_context.py"), run_name="exercise")
for budget in (4, 6):
    for bits, runtime in ((4, 0.5), (3, 0.5), (3, 1.0)):
        cells = [f"{st['longest_context'](budget, bits, h, b, runtime):7,}" for h, b in ((32, 16), (8, 8))]
        print(f"{budget} GiB, {bits}-bit weights, runtime {runtime} GiB: 32 heads 16-bit {cells[0]},"
              f" 8 heads 8-bit {cells[1]}")
