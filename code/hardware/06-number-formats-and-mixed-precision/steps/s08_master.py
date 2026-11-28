"""The same 300 steps, k = 256, with float32 master weights and the forward under bfloat16
autocast on the CPU: matrix products in bfloat16, the loss and the update in float32."""
from precision_runs import run

K = 256
plain, _ = run("float32", k=K)
mixed, skipped = run("bfloat16", k=K)
print(f"{'step':>5s} {'float32':>8s} {'bfloat16 autocast':>18s}")
for (step, a), (_, b) in zip(plain, mixed, strict=True):
    print(f"{step:5d} {a:8.3f} {b:18.3f}")
print(f"updates skipped for inf or NaN: {skipped}")
