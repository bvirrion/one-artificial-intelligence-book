"""Test bits per pixel during training: the fair first mask (A) against the leaky one (B)."""
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_sequence import digits  # noqa: E402
from s04_network import PixelCNN  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
tr, _, te, _ = digits()
curves = {}
for first in "AB":  # the loop of s05_train.train, with the test score every 50 steps
    model, g = PixelCNN(first=first), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    curves[first] = []
    for step in range(1001):
        if step % 50 == 0:
            with torch.no_grad():
                bits = F.cross_entropy(model(te), te[:, 0]).item() / math.log(2)
                curves[first].append(bits)
        if step == 1000:
            break
        x = tr[torch.randint(len(tr), (64,), generator=g)]
        loss = F.cross_entropy(model(x), x[:, 0])
        opt.zero_grad()
        loss.backward()
        opt.step()
OUT.mkdir(parents=True, exist_ok=True)
pairs = enumerate(zip(curves["A"], curves["B"], strict=True))
rows = ["step,fair,leaky"] + [f"{50 * i},{a:.4f},{b:.4f}" for i, (a, b) in pairs]
(OUT / "curves.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
