"""300 steps of SMALL, each backward one micro-batch of a step accumulated over k = 256: in
float32, and with a float16 copy of the weights running forward and backward, unscaled."""
from precision_runs import run

K = 256
plain, _ = run("float32", k=K)
half, skipped = run("float16", k=K)
print(f"{'step':>5s} {'float32':>8s} {'float16, unscaled':>18s}")
for (step, a), (_, b) in zip(plain, half, strict=True):
    print(f"{step:5d} {a:8.3f} {b:18.3f}")
print(f"updates skipped for inf or NaN: {skipped}")
