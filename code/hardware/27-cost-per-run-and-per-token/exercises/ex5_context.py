"""Exercise 27.5: the H100's cost per million tokens at batch 16 as the context grows, and the
share of each step spent reading the KV cache."""
import common  # noqa: F401
from inputs import part
from serving import decode, per_million

h100 = part("H100")
for context in (128, 512, 2048, 4096):
    ops, nbytes = decode(16, context)
    share = h100.op_time(ops[1]) / h100.compute_time(ops)
    print(f"context {context:5}: ${per_million('H100', 16, context):.3f} per million, "
          f"cache {share:4.0%} of the step, {nbytes / 1e9:5.1f} GB")
