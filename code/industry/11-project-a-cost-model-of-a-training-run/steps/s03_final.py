"""Stage 3, the final run: the stated GPU-hours at three rental prices, the stated $2 among
them, and the price a published estimate implies."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record, (low, base, high) = cm.runs(), cm.ranges()["gpu_hour_price"]
for r in record.values():
    costs = ", ".join(f"${cm.final_run_cost(r, p) / 1e6:.3f}M at ${p:.2f}"
                      for p in (low, base, high))
    print(f"{r.name}: {costs}")
AI_INDEX = 170e6        # Llama 3.1 405B, the AI Index 2025's estimate at rental prices
implied = AI_INDEX / record["Llama 3.1 405B"].gpu_hours
print(f"the AI Index's $170M for Llama 3.1 405B implies ${implied:.2f} a GPU-hour")
