"""Stage 2, compute: 6 x active parameters x tokens against the stated GPU-hours, as FLOP/s
delivered by each GPU and as a share of the H100's dense peak at 16 and at 8 bits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record, rng = cm.runs(), cm.ranges()
bf16, fp8 = rng["peak_bf16_dense"][1] * 1e12, rng["peak_fp8_dense"][1] * 1e12
ds, ll = record["DeepSeek-V3"], record["Llama 3.1 405B"]
pre = next(float(s["gpu_hours"]) for s in cm.load("run_stages.csv")
           if s["stage"] == "pre-training")
for r in (ds, ll):
    print(f"{r.name}: 6PD = {cm.run_flop(r):.3e} FLOP")
print(f"  stated for Llama 3.1 405B: {ll.stated_flop:.1e}")
cases = ((ds, "all hours", ds.gpu_hours), (ds, "pre-training", pre),
         (ll, "all hours", ll.gpu_hours))
for r, label, hours in cases:
    a = cm.run_flop(r) / (hours * 3600)
    print(f"{r.name:15} {label:12} {a / 1e12:4.0f} TFLOP/s a GPU: {a / bf16:5.1%} of 16-bit"
          f" peak, {a / fp8:5.1%} of 8-bit")
