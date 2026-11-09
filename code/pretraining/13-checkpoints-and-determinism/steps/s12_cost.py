import time

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir

corpus = load_corpus("base")
PATH = cache_dir() / "pretraining-13" / "cost.pt"
g = torch.Generator().manual_seed(0)
print("model           parameters   checkpoint   bytes per parameter   save, s   update, s   save / update")
for name, d, layers in (("G2", 48, 2), ("G3", 64, 2), ("d=128, 4 blocks", 128, 4), ("d=256, 6 blocks", 256, 6)):
    torch.manual_seed(1)
    model = GPT(GPTConfig(corpus.tok.vocab_size, d=d, heads=4, layers=layers, block_size=64))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start = time.perf_counter()
    for _ in range(5):
        x, y = batch(corpus.train, 64, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    update = (time.perf_counter() - start) / 5
    start = time.perf_counter()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 5}, PATH)
    save = time.perf_counter() - start
    size, params = PATH.stat().st_size, sum(p.numel() for p in model.parameters())
    print(f"{name:<16}{params:11,d}{size / 1e6:10.1f} MB{size / params:16.1f}{save:13.3f}{update:11.3f}"
          f"{save / update:14.1f}")
PATH.unlink()
