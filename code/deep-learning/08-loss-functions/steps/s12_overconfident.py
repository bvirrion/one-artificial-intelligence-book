import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits(train=300)
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = mlp((64, 128, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.5)
print(" step  train loss  held-out loss  held-out accuracy  mean confidence")
for step in range(6001):
    if step in (0, 100, 300, 1000, 3000, 6000):
        with torch.no_grad():
            z = model(tx)
            top = z.softmax(1).max(1).values.mean().item()
            train_loss, held_out = F.cross_entropy(model(x), train_y).item(), F.cross_entropy(z, test_y).item()
            print(f"{step:5d}  {train_loss:10.4f}  {held_out:13.3f}"
                  f"  {(z.argmax(1) == test_y).float().mean().item():17.3f}  {top:15.3f}")
    loss = F.cross_entropy(model(x), train_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
