import time

import torch
from lab.images import load_fashion
from lab.nets import small_cnn, small_resnet
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:10_000], train_y[:10_000]


def train(model, epochs=5):
    """Adam at 0.001 with a cosine schedule (chapter 12), batches of 64, on 10,000 images."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * 157)
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        right = sum((model(a).argmax(1) == b).sum().item()
                    for a, b in zip(test_x.split(1000), test_y.split(1000), strict=True))
    return right / len(test_y)


models = {"small_cnn": lambda: small_cnn(1, 10), "ResNet-8": lambda: small_resnet(1),
          "ResNet-20": lambda: small_resnet(3)}
for name, make in models.items():
    torch.manual_seed(0)
    model, start = make(), time.perf_counter()
    accuracy = train(model)
    count = sum(p.numel() for p in model.parameters())
    print(f"{name:9s} {count:7d} parameters  test accuracy {accuracy:.3f}"
          f"  {time.perf_counter() - start:.0f} s on this laptop")
