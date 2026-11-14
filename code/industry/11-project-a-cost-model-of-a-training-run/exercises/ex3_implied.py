"""Exercise 3: the GPU-hour price behind the AI Index's $170M for Llama 3.1 405B, and DeepSeek-V3
at that price."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record = cm.runs()
implied = 170e6 / record["Llama 3.1 405B"].gpu_hours
print(f"implied price: ${implied:.3f} a GPU-hour")
print(f"DeepSeek-V3 at it: ${cm.final_run_cost(record['DeepSeek-V3'], implied) / 1e6:.2f}M")
for label, p in zip(("low", "base", "high"), cm.ranges()["gpu_hour_price"], strict=True):
    print(f"  {label:4} ${p:.2f}: {implied / p:.2f} x")
