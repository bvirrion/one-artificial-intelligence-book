import torch
from lab.images import load_digits
from lab.nets import init_kaiming, mlp
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)


def dead_by_layer(model):
    fractions, h = [], x
    with torch.no_grad():
        for layer in model:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                fractions.append((h.max(dim=0).values == 0).float().mean().item())
    return " ".join(f"{f:.2f}" for f in fractions)


def run(bias):
    torch.manual_seed(0)
    model = init_kaiming(mlp((64, 64, 64, 64, 10)))
    with torch.no_grad():
        for layer in list(model)[:-1]:
            if isinstance(layer, nn.Linear):
                layer.bias.fill_(bias)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    print(f"hidden biases start at {bias}")
    for step in range(2001):
        loss = F.cross_entropy(model(x), train_y)
        if step in (0, 100, 500, 2000):
            accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
            print(f"  step {step:4d}  loss {loss.item():.3f}  accuracy {accuracy:.3f}  dead {dead_by_layer(model)}")
        opt.zero_grad()
        loss.backward()
        opt.step()


counts = torch.bincount(train_y, minlength=10).float() / len(train_y)
print(f"entropy of the training labels: {-(counts * counts.log()).sum().item():.3f}")
run(0.0)
run(-0.5)
run(-0.75)
