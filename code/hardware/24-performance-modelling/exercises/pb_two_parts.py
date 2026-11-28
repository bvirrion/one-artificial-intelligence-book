"""Weekend problem: two published parts, the A100 (FP16 tensor 312 TFLOP/s, 1,555 GB/s) and
TPU v4 (bf16 275 TFLOP/s, 1,200 GB/s), through s10's workloads: the predicted ratio for
training and for decode, what decides each, and how far the training ratio moves when each
part's share of peak is anywhere from 0.4 to 0.6. Published figures; the shares are assumed."""
import contextlib
import io
import itertools

import common  # noqa: F401
from lab.perfmodel import Hardware

with contextlib.redirect_stdout(io.StringIO()):
    import s10_two_designs as s10

A100 = Hardware("A100", 312e12, 1555e9, op_overhead=5e-6, utilisation=0.5)
TPU = Hardware("TPU v4", 275e12, 1200e9, op_overhead=5e-6, utilisation=0.5)
for name, ops in s10.work.items():
    a, t = A100.compute_time(ops), TPU.compute_time(ops)
    share = sum(A100.op_time(op) for op in ops
                if op.flops / (A100.peak_flops * 0.5) >= op.nbytes / A100.bandwidth) / a
    print(f"{name:26} A100 {a * 1e3:8.2f} ms, TPU v4 {t * 1e3:8.2f} ms, TPU/A100 {t / a:.2f}; "
          f"compute-bound share on the A100 {share:.0%}")
for name, ops in s10.work.items():
    ratios = [TPU.with_(utilisation=v).compute_time(ops) / A100.with_(utilisation=u).compute_time(ops)
              for u, v in itertools.product((0.4, 0.5, 0.6), repeat=2)]
    print(f"{name:26} TPU/A100 from {min(ratios):.2f} to {max(ratios):.2f} with shares 0.4 to 0.6")
