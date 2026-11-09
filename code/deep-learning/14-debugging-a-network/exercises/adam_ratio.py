"""The real size of one optimiser step against the weights, for Adam and for SGD, per layer of the chapter's network."""
import torch
from lab.debug import update_ratios
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = train_x[:64].flatten(1), train_y[:64]
OPTIMISERS = (("Adam 0.001", lambda p: torch.optim.Adam(p, lr=1e-3)), ("SGD 0.1", lambda p: torch.optim.SGD(p, lr=0.1)))
for name, make in OPTIMISERS:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = make(model.parameters())
    for step in range(3):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        predicted = update_ratios(model, lr=opt.param_groups[0]["lr"])
        opt.step()
        real = {n: ((p - before[n]).norm() / before[n].norm()).item() for n, p in model.named_parameters()}
        print(f"{name} step {step}: " + "  ".join(f"{n} {real[n]:.1e} (lr*g/w {predicted[n]:.1e})"
                                                    for n in real if n.endswith("weight")))
