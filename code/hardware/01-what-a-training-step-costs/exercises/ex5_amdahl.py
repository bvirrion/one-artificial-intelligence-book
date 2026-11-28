"""Exercise 5: from s07's captured shares, the speedup of a step if one class became k times faster."""
from pathlib import Path

lines = (Path(__file__).resolve().parents[1] / "outputs" / "s07_rates.txt").read_text().splitlines()[2:11]
share = {line[:31].strip(): float(line[31:].split()[0].rstrip("%")) / 100 for line in lines}
for name in ("matrix products", "loss", "views, autograd, dispatch"):
    p = share[name]
    gains = "  ".join(f"k={k}: {1 / (1 - p + p / k):.2f}" for k in (2, 10, 1000))
    print(f"{name:26s} share {p:5.1%}  {gains}")
rest = 1 - share["matrix products"]
print(f"everything but the matrix products 10 times faster: {1 / (share['matrix products'] + rest / 10):.2f}")
