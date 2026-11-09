import torch
from s01_views import augment
from s04_train import trained
from s05_probe import probe
from torch import nn
from torch.nn import functional as F


def supervised(f, h, x, y, steps, augment=augment, loss=None, batch=128, temperature=None,
               lr=3e-3, seed=0, callback=None):
    """The same encoder trained on labels, through a linear layer thrown away afterwards."""
    torch.manual_seed(seed + 2)
    classify = nn.Linear(128, int(y.max()) + 1)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([*f.parameters(), *classify.parameters()], lr=lr)
    losses = []
    for _ in range(steps):
        pick = torch.randint(len(x), (batch,), generator=g)
        value = F.cross_entropy(classify(f(augment(x[pick], g))), y[pick])
        opt.zero_grad()
        value.backward()
        opt.step()
        losses.append(value.item())
    return losses


if __name__ == "__main__":
    labels = {"trainer": "s07_supervised:supervised", "labelled": True, "n": 1_000,
              "data_seed": 1}
    for name, chosen in (("all augmentations", "s01_views:augment"),
                         ("positions only", "s06_shortcut:move")):
        f, _, record = trained(**labels, augment=chosen)
        print(f"supervised on the 1,000 labels, {name:17s}: probe {probe(f):.3f}")
