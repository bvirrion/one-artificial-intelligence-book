"""Exercise 28.7: a configuration whose layout is not published: GPT-3 175B (96 layers,
h 12,288) on 1,024 A100s, batch 1,536, for which Narayanan et al. quote 140 TFLOP/s. The
model's prediction for three plausible layouts. Published inputs, assumed layouts; a model."""
import common  # noqa: F401
from acceptance import fit
from points import Point, dev
from throughput import predict

f, o = fit(dev)
for t, p in ((8, 8), (8, 16), (8, 32)):
    x = Point("GPT-3", "F1", "A100", 96, 12288, 51200, 2048, 1536, t, p, 1024, 140, True)
    print(f"t {t} p {p:2} d {x.d:2} microbatches {x.B // x.d:3}: {predict(x, f, o):5.1f} TFLOP/s")
