import torch


def run(amsgrad, steps=40000, lr=0.05):
    x = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([x], lr=lr, betas=(0.9, 0.99), amsgrad=amsgrad)
    for t in range(1, steps + 1):
        x.grad = torch.tensor([1010.0 if t % 101 == 1 else -10.0])
        opt.step()
        with torch.no_grad():
            x.clamp_(-1.0, 1.0)
    return x.item()


print("gradient 1010 once every 101 steps, -10 otherwise: the best x in [-1, 1] is -1")
print(f"total gradient over one period: {1010 - 100 * 10}, so their sum is smallest at x = -1")
print(f"Adam    ends at x = {run(False):+.3f}")
print(f"AMSGrad ends at x = {run(True):+.3f}")
