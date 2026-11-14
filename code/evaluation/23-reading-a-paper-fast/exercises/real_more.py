"""Exercise 6: more rows of the same public table (GPT-3, Table C.1): does each accuracy fit
its count, is the whole the weighted mean of its parts, and, where the text gives a flagged
share, does it match the table's dirty share?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from paperchecks import counts  # noqa: E402

# name: (all acc, all count, dirty acc, dirty count, clean acc, clean count), as printed
ROWS = {"Symbol Insertion": (66.9, 10000, 66.8, 8565, 67.1, 1435),
        "ReCoRD": (89.5, 10000, 90.3, 6110, 88.2, 3890),
        "BoolQ": (76.0, 3270, 75.8, 1955, 76.3, 1315),
        "PIQA": (82.3, 1838, 89.9, 526, 79.3, 1312),
        "Winograd": (88.6, 273, 90.2, 164, 86.2, 109)}
TEXT = {"PIQA": 29, "Winograd": 45}  # "the overlap analysis flagged N% of examples"
for name, (a, n, d, nd, c, nc) in ROWS.items():
    fits = all(counts(acc, k, decimals=1) for acc, k in ((a, n), (d, nd), (c, nc)))
    mixed = (d * nd + c * nc) / (nd + nc)
    print(f"{name:<17}fits {fits}, adds {nd + nc == n}, mean of parts {mixed:.2f} for {a}, "
          f"dirty {100 * nd / n:.1f}%" + (f", text {TEXT[name]}%" if name in TEXT else ""))
