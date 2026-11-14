"""Exercise 2: one more dependency: the returns policy needs the orders (which country the
order ships to), then the help search needs the shipment as well."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import desk  # noqa: E402

for change in ({}, {"policy": ("orders",)}, {"policy": ("orders",), "help": ("shipment",)}):
    desk.NEEDS.update(change)
    end = max(e for _, e in desk.parallel(desk.MEDIAN).values())
    path = " -> ".join(desk.critical_path(desk.MEDIAN))
    print(f"{str(change):48}: {end:.2f} s, {path}")
