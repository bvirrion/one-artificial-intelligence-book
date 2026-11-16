"""Exercise 7: the bottom half of test digits, after a true top half and a jittered one."""
import math

import _path  # noqa: F401
import torch
from s01_sequence import digits
from s05_train import train
from s09_gated import GatedPixelCNN
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

tr, tr_y, te, te_y = digits()
model = train(GatedPixelCNN(), tr)
judge = LogisticRegression(max_iter=2000).fit(tr.flatten(1).numpy(), tr_y.numpy())
g = torch.Generator().manual_seed(0)
jitter = torch.randint(-2, 3, te[:, :, :4].shape, generator=g)
tops = {"true top": te.clone(), "jittered top": te.clone()}
tops["jittered top"][:, :, :4] = (te[:, :, :4] + jitter).clamp(0, 16)


@torch.no_grad()
def complete(x):
    x = x.clone()
    x[:, :, 4:] = 0
    for r in range(4, 8):
        for c in range(8):
            p = model(x)[:, :, r, c].softmax(1)
            x[:, 0, r, c] = torch.multinomial(p, 1, generator=g)[:, 0]
    return x


for name, x in tops.items():
    with torch.no_grad():
        nll = F.cross_entropy(model(x)[:, :, 4:], te[:, 0, 4:]).item() / math.log(2)
    acc = judge.score(complete(x).flatten(1).numpy(), te_y.numpy())
    print(f"{name}: true bottom half {nll:.3f} bits per pixel;"
          f" completions judged right {acc:.3f}")
