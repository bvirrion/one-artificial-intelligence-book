import torch
from s01_path import f, mlp, train
from s04_power import hvp_at


def edge(lr, steps=3_000, every=25):
    """Full-batch gradient descent at one learning rate: the loss at every step, and the
    top eigenvalue every `every` steps, by 20 power iterations from the last vector."""
    model, losses, tops = mlp(), [], []
    v = torch.randn(3_466, generator=torch.Generator().manual_seed(0))

    def watch(step, theta):
        nonlocal v
        losses.append(f(model, theta).item())
        if step % every == 0:
            hvp = hvp_at(model, theta)
            for _ in range(20):
                w = hvp(v)
                v = w / w.norm()
            tops.append((step, (v @ hvp(v)).item()))

    train(model, lr, steps, watch)
    return losses, tops


if __name__ == "__main__":
    for lr in (0.2, 0.4):
        losses, tops = edge(lr)
        rises = sum(b > a for a, b in zip(losses, losses[1:], strict=False))
        late = [t for s, t in tops if s >= 1_000]
        print(f"lr {lr}: 2/lr = {2 / lr:.1f}; top eigenvalue at step 0 {tops[0][1]:.2f}, "
              f"after step 1,000 between {min(late):.2f} and {max(late):.2f}")
        print(f"   loss {losses[0]:.4f} -> {losses[-1]:.4f}; it rose on {rises} of "
              f"{len(losses) - 1} steps")
