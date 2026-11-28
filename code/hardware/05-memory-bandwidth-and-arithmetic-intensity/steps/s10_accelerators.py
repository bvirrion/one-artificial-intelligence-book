"""Decode and training on two accelerators' published roofs. Decoding B sequences at once
reads each 16-bit weight once for 2 B FLOPs; training reuses each element many times."""
from lab.roofline import Roof, intensity

ROOFS = [Roof(312e12, 1555e9, "A100, FP16 tensor"), Roof(275e12, 1200e9, "TPU v4, bf16")]
d, ff, tokens = 4096, 16384, 4096  # a feed-forward layer of a large model, 4,096 tokens a step
POINTS = {  # name: (FLOPs, bytes) of one d x ff weight matrix, 2 bytes an element
    **{f"decode, batch {b}": (2 * b * d * ff, 2 * (d * ff + b * d + b * ff))
       for b in (1, 8, 64)},
    "training matmul": (2 * tokens * d * ff, 2 * (d * ff + tokens * d + tokens * ff)),
}
for roof in ROOFS:
    print(roof)
    for name, (flops, nbytes) in POINTS.items():
        i = intensity(flops, nbytes)
        top = roof.attainable(i)
        print(f"  {name:16s} {i:8.1f} FLOP/byte  roof {top / 1e12:6.1f} TFLOP/s "
              f"= {top / roof.peak_flops:6.1%} of peak, {roof.limit(flops, nbytes)}")
