"""The two invented gap lists of s08: one mean, two tails."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
steady = [40.0] * 100
stalls = ([25.0] * 24 + [400.0]) * 4
with (OUT / "mean_lie.csv").open("w") as f:
    f.write("token,steady,stalls,steady_clock,stalls_clock\n")
    a = b = 0.0
    for i, (x, y) in enumerate(zip(steady, stalls, strict=True), start=1):
        a, b = a + x, b + y
        f.write(f"{i},{x:.0f},{y:.0f},{a / 1000:.3f},{b / 1000:.3f}\n")
