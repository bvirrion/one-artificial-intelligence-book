import math

import torch
from s01_kernel import circle, init
from s07_standard import net_sp, ntk_sp, standard

x = circle(30)
y = torch.sin(2 * torch.linspace(0, 2 * math.pi, 31)[:-1])


def train_sp(q, lr, steps=200):
    """Full-batch gradient descent on half the mean squared error, standard parameters."""
    for _ in range(steps):
        q = {k: v.requires_grad_() for k, v in q.items()}
        loss = 0.5 * ((net_sp(q, x) - y) ** 2).mean()
        grads = torch.autograd.grad(loss, list(q.values()))
        q = {k: (v - lr * g).detach() for (k, v), g in zip(q.items(), grads, strict=True)}
    return 0.5 * ((net_sp(q, x) - y) ** 2).mean().item()


if __name__ == "__main__":
    print("width   top eigenvalue of Theta/N   loss after 200 steps: lr 0.05   lr 1/top")
    for width in (64, 1_024, 16_384):
        q = standard(init(width))
        top = torch.linalg.eigvalsh(ntk_sp(q, x) / len(x))[-1].item()
        fixed, scaled = train_sp(q, 0.05), train_sp(q, 1 / top)
        print(f"{width:6,d}{top:24.1f}{fixed:27.4g}{scaled:11.4g}")
