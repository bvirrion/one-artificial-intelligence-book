"""Weekend problem: the cheapest token. Cost per million decode tokens of the 6.7B model at
context 128 on the H100 and the A100, batches 1 to 512, at their rental prices and with the
A100 at a hypothetical $2.50 an hour; the A100 price that ties at each batch; where the order
flips."""
import common  # noqa: F401
from inputs import PRICE_HOUR
from serving import per_million

HYPOTHETICAL = 2.50
last_cheaper = flip = None
for batch in (1, 4, 16, 64, 128, 256, 512):
    h, a = per_million("H100", batch, 128), per_million("A100", batch, 128)
    cheap = a * HYPOTHETICAL / PRICE_HOUR["A100"]
    tie = PRICE_HOUR["A100"] * h / a
    print(f"batch {batch:3}: H100 {h:.3f}  A100 {a:.3f}  A100 at $2.50 {cheap:.3f}  "
          f"tie at ${tie:.2f}")
    if cheap < h:
        last_cheaper = batch
    elif flip is None:
        flip = batch
print(f"at $2.50 the A100 is cheaper up to batch {last_cheaper}; the H100 from batch {flip}")
