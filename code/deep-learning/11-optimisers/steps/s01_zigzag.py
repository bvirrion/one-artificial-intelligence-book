import torch

KAPPA = 50.0


def grad(p):
    return torch.tensor([p[0], KAPPA * p[1]])


p, lr = torch.tensor([10.0, 1.0]), 1.9 / KAPPA
for step in range(1, 401):
    p = p - lr * grad(p)
    if step <= 4 or step % 100 == 0:
        print(f"step {step:3d}  x {p[0].item():8.4f}  y {p[1].item():8.4f}")
print("lr just under 2/50: y flips sign every step, while x crawls by a factor 1 - lr =", round(1 - lr, 3))
