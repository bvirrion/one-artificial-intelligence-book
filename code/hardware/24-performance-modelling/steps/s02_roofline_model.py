"""A first step-time model: each operator at the larger of its arithmetic at peak and its
traffic at the measured bandwidth, nothing per call, summed over SMALL's training step."""
from lab.base_model import SMALL
from lab.perfmodel import gpt_ops
from laptop import laptop

hw = laptop()
print(f"{hw.name}: {hw.peak_flops / 1e9:.1f} GFLOP/s, {hw.bandwidth / 1e9:.1f} GB/s, "
      "measured in chapter 5")
ops = gpt_ops(SMALL, B=16, T=64)
by_limit = {"compute": [0, 0.0], "memory": [0, 0.0]}
for op in ops:
    limit = "compute" if op.flops / hw.peak_flops > op.nbytes / hw.bandwidth else "memory"
    by_limit[limit][0] += op.count
    by_limit[limit][1] += hw.op_time(op)
for limit, (n, seconds) in by_limit.items():
    print(f"{limit}-bound operators: {n:3} calls, {seconds * 1e3:5.2f} ms")
print(f"predicted step: {hw.compute_time(ops) * 1e3:.2f} ms")
