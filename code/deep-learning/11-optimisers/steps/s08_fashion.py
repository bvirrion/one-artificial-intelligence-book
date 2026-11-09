import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
OPTIMISERS = {
    "SGD lr 0.1": lambda p: torch.optim.SGD(p, lr=0.1),
    "SGD momentum 0.9 lr 0.01": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "RMSProp lr 0.001": lambda p: torch.optim.RMSprop(p, lr=0.001),
    "Adam lr 0.001": lambda p: torch.optim.Adam(p, lr=0.001),
}
print("784-128-10, 5000 images, 5 epochs, batch 64: test accuracy over five seeds")
for name, make in OPTIMISERS.items():
    scores = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = mlp((784, 128, 10))
        opt = make(model.parameters())
        for _ in range(5):
            for batch in torch.randperm(5000).split(64):
                loss = F.cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
    s = torch.tensor(scores)
    print(f"{name:25s} mean {s.mean():.3f}  std {s.std():.3f}  min {s.min():.3f}  max {s.max():.3f}")
