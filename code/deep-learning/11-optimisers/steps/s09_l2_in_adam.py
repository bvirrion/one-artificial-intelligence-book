import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, _, _ = load_digits()
x = train_x.flatten(1)


def train(make, steps=500):
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    opt = make(model.parameters())
    squares = torch.zeros_like(model[0].weight)
    for _ in range(steps):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        squares += model[0].weight.grad**2
        opt.step()
    return model[0].weight.detach(), (squares / steps).sqrt()


plain, size = train(lambda p: torch.optim.Adam(p, lr=0.001))
l2, _ = train(lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=0.1))
order = size.flatten().argsort()
print("first layer, weights grouped by the size of their gradient (root mean square over training)")
print("quarter   gradient size   |w| with L2 inside Adam / |w| without")
for k, part in enumerate(order.chunk(4)):
    ratio = l2.flatten()[part].abs().sum() / plain.flatten()[part].abs().sum()
    print(f"{k + 1:7d}   {size.flatten()[part].mean().item():13.5f}   {ratio.item():.3f}")
