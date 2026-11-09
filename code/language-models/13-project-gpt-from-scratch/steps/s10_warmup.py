import torch
import torch.nn.functional as F
from lab.base_model import BASE, decay_groups
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.schedules import warmup_cosine
from torch import nn

corpus = load_corpus("base")
for lr, warmup in ((2e-3, 550), (2e-3, 0), (1e-2, 550), (1e-2, 0)):
    torch.manual_seed(1)
    model = GPT(BASE)
    g = torch.Generator().manual_seed(1)
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=lr)
    losses, norms = [], []
    for step in range(400):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, 11_000, warmup, lr)
        x, y = batch(corpus.train, BASE.block_size, 8, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        norms.append(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        losses.append(loss.item())
    means = "  ".join(f"{sum(losses[i:i + 100]) / 100:.2f}" for i in range(0, 400, 100))
    print(f"peak {lr:.0e}, warm-up {warmup:3d}: mean loss by hundred steps {means}; largest norm {max(norms):.1f}")
