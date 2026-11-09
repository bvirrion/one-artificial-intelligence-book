import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
print("784-128-10, 5000 images, batch 64: mean training loss per epoch")
for lr, beta in ((0.03, 0.0), (0.1, 0.0), (0.3, 0.0), (0.3, 0.9)):
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=beta)
    losses = []
    for _ in range(5):
        total = 0.0
        for batch in torch.randperm(5000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(f"{total / 79:.3f}")
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    step = lr / (1 - beta)
    print(f"lr {lr:4}  momentum {beta}  step lr/(1 - beta) {step:4.2f}  loss {' '.join(losses)}  test {accuracy:.3f}")
