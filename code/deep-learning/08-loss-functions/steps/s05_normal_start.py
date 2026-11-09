import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
LOSSES = {"cross-entropy": lambda z, t: F.cross_entropy(z, t),
          "squared error on softmax": lambda z, t: F.mse_loss(F.softmax(z, dim=1), F.one_hot(t, 10).float()),
          "squared error on logits": lambda z, t: F.mse_loss(z, F.one_hot(t, 10).float())}
RATES = {"cross-entropy": 0.1, "squared error on softmax": 1.0, "squared error on logits": 0.1}
for name, loss_fn in LOSSES.items():
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=RATES[name])
    for _ in range(20):
        order = torch.randperm(5000)
        for i in range(0, 5000, 64):
            batch = order[i : i + 64]
            loss = loss_fn(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"{name:26s} lr {RATES[name]:3.1f}  test accuracy {accuracy:.3f}")
