"""Exercise 1: DeepSeek-V3's stages as shares of its GPU-hours, and its pre-training hours per
trillion tokens against the report's own 180K."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

stages = [s for s in cm.load("run_stages.csv") if s["run"] == "DeepSeek-V3"]
total = sum(float(s["gpu_hours"]) for s in stages)
for s in stages:
    h = float(s["gpu_hours"])
    print(f"{s['stage']:18} {h / 1e3:6,.0f}K  {h / total:6.2%}  ${h * 2 / 1e6:.3f}M at $2")
pre = float(stages[0]["gpu_hours"])
print(f"pre-training per trillion tokens: {pre / 14.8 / 1e3:.1f}K GPU-hours")
