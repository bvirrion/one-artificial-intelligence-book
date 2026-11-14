"""Exercise 2: the Llama 3.1 family's GPU-hours at three prices, the flagship's share, and the
location-based emissions per GPU-hour that the model card's figures imply."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

EMISSIONS = {"8B": 420, "70B": 2_040, "405B": 8_930}      # tons CO2eq, location-based (card)

family = {s["stage"]: float(s["gpu_hours"]) for s in cm.load("run_stages.csv")
          if s["run"] == "Llama 3.1"}
total = sum(family.values())
low, base, high = cm.ranges()["gpu_hour_price"]
print(f"family {total / 1e6:.2f}M GPU-hours: ${total * low / 1e6:.1f}M, ${total * base / 1e6:.1f}M,"
      f" ${total * high / 1e6:.1f}M at ${low}, ${base}, ${high}")
for size, h in family.items():
    print(f"  {size:4} {h / total:6.1%} of the hours, {EMISSIONS[size] * 1e3 / h:.3f} kg CO2eq a GPU-hour")
