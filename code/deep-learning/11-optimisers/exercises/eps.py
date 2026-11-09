"""Adam's epsilon on the digits: 300 full-batch steps at lr 0.01 for three values of eps."""
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
for eps in (1e-8, 1e-3, 1.0):
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, eps=eps)
    for _ in range(300):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    v = opt.state[model[0].weight]["exp_avg_sq"]
    accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"eps {eps:g}: loss {loss.item():.3f}  test {accuracy:.3f}  median sqrt(v) {v.sqrt().median().item():.2e}")
