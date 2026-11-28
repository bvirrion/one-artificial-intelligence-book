"""Choosing by cost: dollars per 10^18 FLOPs for training at the same share of peak, and per
million decode tokens at three serving points, on each part at its price; and the A100 price
at which it would cost the same as the H100 for each."""
from inputs import PRICE_HOUR, part
from serving import per_million

rows = {"training, MFU 0.41": lambda name: PRICE_HOUR[name] * 1e18
        / (0.41 * part(name).peak_flops * 3600)}
for batch, context in ((1, 2048), (16, 2048), (512, 128)):
    rows[f"decode {batch}, ctx {context}"] = (lambda name, b=batch, c=context:
                                              per_million(name, b, c))
for name, cost in rows.items():
    h, a = cost("H100"), cost("A100")
    even = PRICE_HOUR["A100"] * h / a
    print(f"{name:19} H100 {h:6.3f}  A100 {a:6.3f}  A100/H100 {a / h:4.2f}  "
          f"even at ${even:.2f}/h")
