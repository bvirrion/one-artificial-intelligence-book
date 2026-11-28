"""Cost per million output tokens on each part at its rental price, at short and long context
and batches from 1 to 512: lab.perfmodel prices each decode step; '-' where the batch's KV
cache does not fit beside the weights in 80 GB."""
from serving import P, per_million


def show(x):
    return f"{x:7.3f}" if x else "      -"


print(f"{P / 1e9:.2f} billion parameters, bfloat16; dollars per million tokens")
for context in (128, 2048):
    for batch in (1, 16, 128, 512):
        h, a = per_million("H100", batch, context), per_million("A100", batch, context)
        ratio = f"{a / h:5.2f}" if h and a else "    -"
        print(f"context {context:4}, batch {batch:3}: H100 {show(h)}  A100 {show(a)}  "
              f"A100/H100 {ratio}")
