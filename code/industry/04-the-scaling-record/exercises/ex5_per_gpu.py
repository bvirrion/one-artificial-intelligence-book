"""Exercise 5: the training FLOP/s each GPU sustained, from 6PD (active parameters) and the
stated GPU-hours, where a report gives both tokens and GPU-hours."""
from common import step

s = step("s04_active.py")
for r in s["rows"]:
    if r["gpu_hours"] and r["tokens"]:
        flop = s["six_pd"](r["active"] or r["parameters"], r["tokens"])
        print(f"{r['model']:12} {r['gpu']:10} {flop / (r['gpu_hours'] * 3600) / 1e12:6.0f} TFLOP/s per GPU")
g = next(r for r in s["rows"] if r["model"] == "gpt-oss-120b")
for rate in (150e12, 330e12):
    tokens = rate * g["gpu_hours"] * 3600 / (6 * g["active"])
    print(f"gpt-oss-120b at {rate / 1e12:.0f} TFLOP/s per GPU would have seen {tokens / 1e12:.0f}T tokens")
ds = next(r for r in s["rows"] if r["model"] == "DeepSeek-V3")
pre = s["six_pd"](ds["active"], ds["tokens"]) / (2_664_000 * 3600) / 1e12
print(f"DeepSeek-V3 on its 2,664K pretraining hours alone (Table 1): {pre:.0f} TFLOP/s per GPU")
