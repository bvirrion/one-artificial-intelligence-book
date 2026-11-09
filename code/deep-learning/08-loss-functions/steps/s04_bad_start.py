import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
LOSSES = {"cross-entropy": lambda z, y: F.cross_entropy(z, y),
          "squared error": lambda z, y: F.mse_loss(F.softmax(z, dim=1), F.one_hot(y, 10).float())}
for name, loss_fn in LOSSES.items():
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    with torch.no_grad():
        model[-1].bias[9] += 12.0
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    print(name)
    for step in range(1001):
        if step in (0, 10, 50, 200, 1000):
            with torch.no_grad():
                accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
                ce = F.cross_entropy(model(tx), test_y).item()
            print(f"  step {step:4d}  test accuracy {accuracy:.3f}  test cross-entropy {ce:.3f}")
        loss = loss_fn(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
