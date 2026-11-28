"""Exercise 27.6: the largest batch that fits in 80 GB beside the weights at each context, and
the H100's cost per million tokens there."""
import common  # noqa: F401
from serving import decode, per_million

for context in (512, 2048, 8192, 32768):
    batch = max(b for b in range(1, 4097) if decode(b, context)[1] <= 80e9)
    print(f"context {context:6}: batch up to {batch:4}, ${per_million('H100', batch, context):.3f} "
          f"per million tokens")
