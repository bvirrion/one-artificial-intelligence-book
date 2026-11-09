"""Temperature scaling: one number, fitted after training, changes the loss and not the accuracy."""
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits(train=300)
x, tx = train_x.flatten(1), test_x.flatten(1)
val_x, val_y, tx, ty = tx[:200], test_y[:200], tx[200:], test_y[200:]
torch.manual_seed(0)
model = mlp((64, 128, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.5)
for _ in range(6000):
    loss = F.cross_entropy(model(x), train_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    val_z, test_z = model(val_x), model(tx)
log_t = torch.zeros(1, requires_grad=True)
fit = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)


def closure():
    fit.zero_grad()
    value = F.cross_entropy(val_z / log_t.exp(), val_y)
    value.backward()
    return value


fit.step(closure)
t = log_t.exp().item()
for name, s in (("before", 1.0), ("after", t)):
    z = test_z / s
    print(f"{name:6s} T = {s:.3f}  test loss {F.cross_entropy(z, ty).item():.3f}"
          f"  test accuracy {(z.argmax(1) == ty).float().mean().item():.3f}"
          f"  mean confidence {z.softmax(1).max(1).values.mean().item():.3f}")
