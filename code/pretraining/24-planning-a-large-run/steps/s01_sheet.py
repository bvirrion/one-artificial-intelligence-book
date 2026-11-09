import time

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import RunConfig, param_groups
from lab.runplan import plan

cfg = RunConfig(steps=6000)  # G3 and the book's recipe, three times as long as ch. 17's run
corpus = load_corpus(cfg.corpus)
torch.manual_seed(cfg.seed)
model = GPT(GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size))
opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.peak)
g = torch.Generator().manual_seed(cfg.seed)
for i in range(110):  # ten updates to warm up, then a hundred timed
    if i == 10:
        start = time.perf_counter()
    x, y = batch(corpus.train, cfg.block_size, cfg.batch, g)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
rate = 100 * cfg.batch * cfg.block_size / (time.perf_counter() - start)
tokens = cfg.steps * cfg.batch * cfg.block_size
sheet = plan(cfg, tokens, rate)
print(f"run         G3, {sheet.updates:,} updates of {cfg.batch} windows of {cfg.block_size} tokens: {tokens:,} tokens")
print(f"parameters  {sheet.parameters:,}; rate {rate:,.0f} tokens a second, measured on 100 updates")
print("memory      " + ", ".join(f"{k} {v / 1e6:.2f} MB" for k, v in sheet.memory.items()))
print(f"disk        {sheet.checkpoint_bytes / 1e6:.2f} MB a checkpoint: parameters and two moments")
print(sheet.table())
