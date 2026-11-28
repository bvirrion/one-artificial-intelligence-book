"""Chapter 1's SMALL training step as lab.perfmodel's operators: each one's calls, FLOPs,
bytes and intensity, summed over the forward, the backward and the optimiser."""
from collections import defaultdict

from lab.base_model import SMALL
from lab.perfmodel import calls, gpt_ops

ops = gpt_ops(SMALL, B=16, T=64)
rows = defaultdict(lambda: [0, 0.0, 0.0])
for op in ops:
    row = rows[op.name.removesuffix(", backward")]
    row[0] += op.count
    row[1] += op.count * op.flops
    row[2] += op.count * op.nbytes
print(f"{'operator':22}{'calls':>6}{'MFLOP':>10}{'MB':>9}{'FLOP/byte':>11}")
for name, (n, f, b) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
    print(f"{name:22}{n:6}{f / 1e6:10.1f}{b / 1e6:9.1f}{f / b:11.2f}")
flops = sum(op.count * op.flops for op in ops)
nbytes = sum(op.count * op.nbytes for op in ops)
print(f"{'step':22}{calls(ops):6}{flops / 1e6:10.1f}{nbytes / 1e6:9.1f}{flops / nbytes:11.2f}")
