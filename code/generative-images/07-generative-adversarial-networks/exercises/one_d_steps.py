"""Exercise 5: the 1D game of s01 with one discriminator step per generator step, and with five."""
import _path  # noqa: F401
import torch
from s01_1d import mlp, real, train

probe = torch.randn(20000, 1, generator=torch.Generator().manual_seed(9))
for d_steps in (1, 5):
    G, D = mlp(seed=0), mlp(seed=1)
    trace = []

    def record(step, G=G, trace=trace):
        if step % 500 == 0:
            with torch.no_grad():
                x = G(probe)
            trace.append(f"{x.mean():.2f}/{x.std():.2f}")

    train(G, D, real, 4000, d_steps=d_steps, every=record)
    print(f"{d_steps} D step(s): mean/sd every 500 steps " + " ".join(trace))
print("target: 1.50/0.50")
