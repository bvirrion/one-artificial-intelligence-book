"""The roofline's prediction for s06's product at batch sizes 1 to 64, in each format: W read
once (with one 4-byte scale per row for the integer formats), x and y in float32, 2 R K B
operations, against chapter 5's peak (151.1 GFLOP/s) and triad bandwidth (24.0 GB/s), as if
every format ran at the float32 peak. The batch at which each format stops being memory-bound.
Counted."""
from lab.roofline import Roof

R = K = 8192
roof = Roof(151.1e9, 24.0e9)
for name, bits in (("float32", 32), ("int8", 8), ("int4", 4)):
    weights = R * K * bits / 8 + (4 * R if bits < 32 else 0)
    times = {}
    for b in (1, 2, 4, 8, 16, 32, 64):
        ops, nbytes = 2 * R * K * b, weights + 4 * K * b + 4 * R * b
        times[b] = (roof.predict(ops, nbytes) * 1e3, roof.limit(ops, nbytes))
    first = next(b for b, (_, lim) in times.items() if lim == "compute")
    print(f"{name:7s}: " + ", ".join(f"B {b} {t:5.1f} ms" for b, (t, _) in times.items())
          + f"; compute-bound from B = {first}")
