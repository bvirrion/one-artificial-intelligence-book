import numpy as np
import torch
from s01_curve import digits, stratified

torch.set_num_threads(1)


def train(Xp, lab, yp, weight, sigma=0.3, steps=600, seed=0):
    """A 64-128-10 network on the labelled rows, with Gaussian input noise. With weight > 0, add the consistency
    term: the squared difference between its softmax outputs for two noisy copies of 256 pool rows per step."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    P = torch.tensor(Xp, dtype=torch.float32)
    Xl, yl = P[lab], torch.tensor(yp[lab])
    for step in range(steps):
        loss = torch.nn.functional.cross_entropy(net(Xl + sigma * torch.randn(Xl.shape, generator=g)), yl)
        if weight:
            U = P[torch.randint(0, len(P), (256,), generator=g)]
            a = torch.softmax(net(U + sigma * torch.randn(U.shape, generator=g)), 1)
            b = torch.softmax(net(U + sigma * torch.randn(U.shape, generator=g)), 1)
            loss = loss + weight * min(1.0, step / 200) * ((a - b) ** 2).sum(1).mean()  # weight ramped up
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def accuracy(net, X, y):
    with torch.no_grad():
        return (net(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy() == y).mean()


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    print("20 labels, 600 steps; test accuracy over 10 draws")
    for weight in (0, 1):
        accs = [accuracy(train(Xp, stratified(yp, 2, s), yp, weight, seed=s), Xt, yt) for s in range(10)]
        name = "labels only          " if weight == 0 else "with consistency, w=1"
        print(f"{name}: mean {np.mean(accs):.3f}, sd {np.std(accs):.3f}, worst {np.min(accs):.3f}")
