"""Computed: how many time series a set of labels makes, and what they cost a day, at an assumed 16 bytes a sample (an
8-byte time and an 8-byte value, before any compression) and one sample every 10 seconds."""
from math import prod

PER_DAY = 86400 / 10 * 16  # bytes per series per day
LABELS = {"metric": 20, "rank": 1000, "phase": 5}
print(f"one series: {PER_DAY / 1e3:.0f} kB a day")
for name, labels in (
    ("metric", {"metric": 20}),
    ("metric x rank", {"metric": 20, "rank": 1000}),
    ("metric x rank x phase", LABELS),
    ("... x run id, 50 runs", {**LABELS, "run": 50}),
    ("... x step, a day of steps", {**LABELS, "step": 86400 / 0.21}),
):
    series = prod(labels.values())
    print(f"{name:28} {series:15,.0f} series  {series * PER_DAY / 1e9:12,.1f} GB a day")
