import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
batches = torch.randint(0, 1400, (300, 64), generator=torch.Generator().manual_seed(0))
for reduction, lr in (("mean", 0.5), ("sum", 0.5), ("sum", 0.5 / 64)):
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for batch in batches:
        loss = F.cross_entropy(model(x[batch]), train_y[batch], reduction=reduction)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
        total = F.cross_entropy(model(tx), test_y).item()
    print(f"reduction {reduction:4s}  lr {lr:.5f}  test accuracy {accuracy:.3f}  test loss {total:.3f}")
