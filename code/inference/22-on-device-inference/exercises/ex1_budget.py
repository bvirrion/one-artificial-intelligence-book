"""Exercise 1: step 2's budget for SMALL, a width-256 model and a 1B model, and which fit two budgets."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s02_budget.py"), run_name="exercise")
MIB, GIB = 2**20, 2**30
rows = [("SMALL, 32-bit, 64", 171_264, 2, 64, 64, 32, 32, MIB),
        ("width 256, 32-bit, 128", 3_458_560, 4, 256, 128, 32, 32, MIB),
        ("1B, 4-bit, 2,048", 1.0e9, 16, 2048, 2048, 4, 16, GIB),
        ("1B, 4-bit, 8,192", 1.0e9, 16, 2048, 8192, 4, 16, GIB)]
for name, params, layers, d, context, bits, kv_bits, unit in rows:
    w, kv = st["budget"](params, layers, d, context, bits, kv_bits)
    label = "MiB" if unit == MIB else "GiB"
    print(f"{name:24} weights {w / unit:6.2f} {label}, keys and values {kv / unit:5.2f} {label},"
          f" total {(w + kv) / unit:6.2f} {label}")
