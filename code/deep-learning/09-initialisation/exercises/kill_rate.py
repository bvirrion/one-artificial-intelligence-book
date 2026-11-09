"""A large learning rate kills units that started alive."""
import torch
from lab.images import load_digits
from lab.nets import init_kaiming, mlp
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)


def dead(model):
    fractions, h = [], x
    with torch.no_grad():
        for layer in model:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                fractions.append((h.max(dim=0).values == 0).float().mean().item())
    return " ".join(f"{f:.2f}" for f in fractions)


print("     lr   dead by layer at the start   after 500 steps   loss    test accuracy")
for lr in (0.1, 0.5, 1.0, 3.0, 10.0):
    torch.manual_seed(0)
    model = init_kaiming(mlp((64, 64, 64, 64, 10)))
    start = dead(model)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(500):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"{lr:7.1f}   {start:26s}   {dead(model):15s}   {loss.item():5.3f}   {accuracy:.3f}")
