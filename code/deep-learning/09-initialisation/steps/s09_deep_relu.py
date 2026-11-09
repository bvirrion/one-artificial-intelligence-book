import torch
from lab.images import load_fashion
from lab.nets import init_kaiming, init_xavier, mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)


def run(depth, init, seed):
    torch.manual_seed(seed)
    model = init(mlp((784, *[64] * depth, 10)))
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    for _ in range(10):
        order = torch.randperm(5000)
        for i in range(0, 5000, 64):
            batch = order[i : i + 64]
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (model(tx).argmax(1) == test_y).float().mean().item()


print("ReLU, width 64, 5000 images, 10 epochs: test accuracy, three seeds")
for depth in (10, 30, 50):
    for name, init in (("Xavier", init_xavier), ("Kaiming", init_kaiming)):
        scores = "  ".join(f"{run(depth, init, seed):.3f}" for seed in range(3))
        print(f"depth {depth:2d}  {name:8s} {scores}")
