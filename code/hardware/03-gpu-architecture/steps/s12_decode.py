"""One decode step of the lab's BASE model: each weight is read once a step, whatever the batch,
and each sequence in the batch adds 2 FLOPs per weight. The batch sets the FLOPs a byte."""
from lab.accounting import parameters
from lab.base_model import BASE

PEAK_FP32, BANDWIDTH = 19.5e12, 1555e9          # A100 data sheet
p = parameters(BASE)
P = p["total"] - p["token"] - p["position"]     # the embeddings are looked up, one row each
weight_bytes = 4 * P
print(f"BASE: {p['total']:,} parameters, {P:,} multiplied at every step, "
      f"{weight_bytes / 1e6:.2f} MB at 4 bytes")
print(f"the A100 does {PEAK_FP32 / BANDWIDTH:.1f} FP32 FLOPs in the time it reads one byte")
read = weight_bytes / BANDWIDTH
for B in (1, 8, 64, 512):
    flops = 2 * P * B                   # attention over the cache is left out
    print(f"batch {B:3d}: {flops / weight_bytes:5.1f} FLOPs a byte; reading the weights "
          f"{read * 1e9:4.0f} ns, the arithmetic {flops / PEAK_FP32 * 1e9:5.0f} ns")
