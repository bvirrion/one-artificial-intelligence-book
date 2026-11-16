import torch
from s01_sequence import digits
from s06_centre import sample
from s09_gated import GatedPixelCNN
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F


def train_conditional(model, x, y, steps=1000, batch=64, lr=2e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), generator=g)
        loss = F.cross_entropy(model(x[i], y[i]), x[i][:, 0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    tr, tr_y, te, te_y = digits()
    model = train_conditional(GatedPixelCNN(classes=10), tr, tr_y)
    judge = LogisticRegression(max_iter=2000).fit(tr.flatten(1).numpy(), tr_y.numpy())
    accuracy = judge.score(te.flatten(1).numpy(), te_y.numpy())
    print(f"judge accuracy on test digits: {accuracy:.3f}")
    g = torch.Generator().manual_seed(0)
    wanted = torch.arange(10)
    try:
        s = sample(model, 100, g, y=wanted)
    except RuntimeError as err:
        print("RuntimeError:", str(err).splitlines()[0])
    wanted = torch.arange(10).repeat_interleave(10)
    s = sample(model, 100, g, y=wanted)
    agree = judge.score(s.flatten(1).numpy(), wanted.numpy())
    print(f"judge agrees with the requested class: {agree:.3f} of 100 samples")
