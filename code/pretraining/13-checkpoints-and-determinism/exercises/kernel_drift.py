"""Exercise: how far two kernel setups drift apart. 1,000 updates of G2 in two child processes, with vector kernels
(AVX2) and without; held-out loss after 100, 400 and 1,000 updates, to eight decimals."""
import os
import random
import subprocess
import sys

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.schedules import warmup_cosine
from torch import nn


def child():
    corpus = load_corpus("base")
    held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
    random.Random(0).shuffle(held)
    real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
    torch.manual_seed(1)
    model = GPT(GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3)
    g = torch.Generator().manual_seed(1)
    out = []
    for step in range(1000):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, 1000, 50, 8e-3)
        x, y = batch(corpus.train, 64, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step + 1 in (100, 400, 1000):
            out.append(f"{full_loss(model, real_val):.8f}")
    print(" ".join(out))


if sys.argv[1:] == ["child"]:
    child()
    sys.exit()
for name, kernels in (("AVX2 kernels", "avx2"), ("no vector kernels", "default")):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": kernels}
    out = subprocess.run([sys.executable, __file__, "child"], env=env, capture_output=True, text=True, check=True)
    print(f"{name:<18} held-out after 100, 400, 1,000 updates: {out.stdout.strip()}")
