import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
print("AdamW lr 0.001, 784-128-10, 5000 images, 10 epochs: test accuracy over five seeds")
for decay in (0.0, 0.01, 0.1, 1.0):
    scores = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = mlp((784, 128, 10))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=decay)
        for _ in range(10):
            for batch in torch.randperm(5000).split(64):
                loss = F.cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
    s = torch.tensor(scores)
    print(f"weight decay {decay:4}  mean {s.mean().item():.4f}  std {s.std().item():.4f}")
