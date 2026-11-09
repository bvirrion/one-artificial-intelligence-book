"""Full-batch training on the digits: the mean size of an update, divided by lr, for AdaGrad and RMSProp."""
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, _, _ = load_digits()
x = train_x.flatten(1)
for name, make in (("AdaGrad", torch.optim.Adagrad), ("RMSProp", torch.optim.RMSprop)):
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    opt, sizes = make(model.parameters(), lr=0.01), []
    for step in range(1, 1001):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        before = model[0].weight.detach().clone()
        opt.step()
        if step in (1, 10, 100, 1000):
            sizes.append(f"{(model[0].weight - before).abs().mean().item() / 0.01:.3f}")
    print(f"{name:8s} update / lr at steps 1, 10, 100, 1000: {'  '.join(sizes)}   final loss {loss.item():.3f}")
