"""Exercise 8: narrow networks against the limit kernel, three seeds, every model stopped
at the training loss 0.03 of s11 (the networks centred, f = net(w) - net(w0))."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_kernel import init, net  # noqa: E402
from s04_limit import limit  # noqa: E402
from s10_regression import predict  # noqa: E402
from s11_alpha import train_scaled, tx, ty, x, y  # noqa: E402

if __name__ == "__main__":
    k, k_test = limit(x), limit(tx, x)
    values, vectors = torch.linalg.eigh(k / len(y))
    c = vectors.T @ y

    def loss(t):
        return 0.5 * (((1 - values) ** t * c) ** 2).sum().item() / len(y)

    steps = next(t for t in range(1, 1_000_000) if loss(t) <= 0.03)
    zero = torch.zeros(len(y))
    kernel = predict(k, k_test, zero, torch.zeros(len(ty)), y, steps=steps)
    print(f"limit kernel: {steps:,} steps to 0.03, test accuracy {kernel.sign().eq(ty).double().mean():.3f}")
    print("seed   width 16   width 64   width 256")
    for seed in (0, 1, 2):
        accs = []
        for width in (16, 64, 256):
            p = init(width, d=64, seed=seed)
            q, _ = train_scaled(p, 1.0)
            accs.append((net(q, tx) - net(p, tx)).sign().eq(ty).double().mean().item())
        print(f"{seed:4d}" + "".join(f"{a:11.3f}" for a in accs))
