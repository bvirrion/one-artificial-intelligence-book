import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from longctx import build  # noqa: E402

corpus, T = load_corpus(), 128
print(f"plain prose, T = {T}: training loss every 100 steps, then validation loss")
for design in ("full", "linformer"):  # linformer: keys and values of all T positions -> 16
    torch.manual_seed(1)
    model = build(design, T)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    losses = []
    for step in range(1, 601):
        x, y = batch(corpus.train, T, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            losses.append(f"{loss:.3f}")
    model.eval()
    with torch.no_grad():
        x, y = batch(corpus.val, T, 64, torch.Generator().manual_seed(3))
        val = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    print(f"  {design:9s} {'  '.join(losses)}   val {val:.3f}")
