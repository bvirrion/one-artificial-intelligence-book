import torch
from s01_kernel import init, net
from s05_change import digits
from s10_regression import ntk2

x, y = digits(300)
tx, ty = digits(397, test=True)


def train_scaled(p, alpha, lr=1.0, target=0.03, cap=20_000):
    """Chizat et al.'s model f = alpha (net(w) - net(w0)), trained on the squared loss
    divided by alpha^2 until the loss in units of y reaches target: a large alpha reaches
    the same outputs with a smaller move of w. Returns the weights and the steps taken."""
    q = {k: v.clone() for k, v in p.items()}
    for step in range(cap):
        q = {k: v.requires_grad_() for k, v in q.items()}
        out = alpha * (net(q, x) - net(p, x))
        loss = 0.5 * ((out - y) ** 2).mean()
        if loss.item() <= target:
            return {k: v.detach() for k, v in q.items()}, step
        grads = torch.autograd.grad(loss / alpha**2, list(q.values()))
        q = {k: (v - lr * g).detach() for (k, v), g in zip(q.items(), grads, strict=True)}
    return {k: v.detach() for k, v in q.items()}, cap


def alignment(k):
    """Kernel-target alignment y'Ky / (|K|_F |y|^2): 1 when K is a multiple of y y'."""
    return (y @ k @ y / (k.norm() * (y @ y))).item()


if __name__ == "__main__":
    print("alpha   kernel change   alignment before -> after   steps to 0.03   "
          "test accuracy, 3 seeds")
    for alpha in (0.25, 1.0, 4.0, 16.0, 64.0):
        rows = []
        for seed in (0, 1, 2):
            p = init(256, d=64, seed=seed)
            q, steps = train_scaled(p, alpha)
            before, after = ntk2(p, x, x), ntk2(q, x, x)
            test = (alpha * (net(q, tx) - net(p, tx))).sign().eq(ty).double().mean().item()
            rows.append(((after - before).norm() / before.norm(), alignment(before),
                         alignment(after), steps, test))
        c, a0, a1, steps, _ = (sum(r[i] for r in rows) / 3 for i in range(5))
        print(f"{alpha:5g}{c:16.4f}{a0:17.3f} -> {a1:.3f}{steps:16,.0f}        "
              + "  ".join(f"{r[4]:.3f}" for r in rows))
