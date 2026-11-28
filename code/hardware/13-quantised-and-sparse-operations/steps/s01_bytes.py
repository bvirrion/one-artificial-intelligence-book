"""What a matrix-vector product reads, for an 8,192 x 8,192 weight matrix in four formats, with
one 4-byte scale per row for the integer ones; and the time the roofline predicts at batch 1,
when the weights must come from memory: chapter 5's measured peak, 151.1 GFLOP/s, and triad
bandwidth, 24.0 GB/s, for one core of this laptop. Counted, never timed."""
from lab.roofline import Roof, intensity

R = K = 8192
roof = Roof(151.1e9, 24.0e9, "laptop core")
flops = 2 * R * K
for name, bits in (("float32", 32), ("bfloat16", 16), ("int8", 8), ("int4", 4)):
    weights = R * K * bits // 8 + (4 * R if bits <= 8 else 0)
    nbytes = weights + 4 * K + 4 * R                    # plus x and y in float32
    t = roof.predict(flops, nbytes)
    print(f"{name:8s}: {bits:2d} bits a weight, {weights / 2**20:6.1f} MiB, intensity"
          f" {intensity(flops, nbytes):5.2f} op/byte, {roof.limit(flops, nbytes)}-bound,"
          f" {t * 1e3:5.2f} ms predicted")
