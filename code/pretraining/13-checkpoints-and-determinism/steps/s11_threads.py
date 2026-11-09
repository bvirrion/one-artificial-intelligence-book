import os
import random
import subprocess
import sys

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from torch import nn


def child():
    """100 updates of G2 from seed 1; print the fingerprint and the held-out loss to eight decimals."""
    corpus = load_corpus("base")
    held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
    random.Random(0).shuffle(held)
    real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
    torch.manual_seed(1)
    model = GPT(GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64))
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    g = torch.Generator().manual_seed(1)
    for _ in range(100):
        x, y = batch(corpus.train, 64, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"fingerprint {digest(model)}, held-out {full_loss(model, real_val):.8f}")


if sys.argv[1:] == ["child"]:
    child()
    sys.exit()
SETUPS = {"1 thread": {"OMP_NUM_THREADS": "1"}, "1 thread, again": {"OMP_NUM_THREADS": "1"},
          "2 threads": {"OMP_NUM_THREADS": "2"},
          "2 threads, matrix library too": {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"},
          "1 thread, no vector kernels": {"OMP_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": "default"}}
for name, env in SETUPS.items():
    out = subprocess.run([sys.executable, __file__, "child"], env={**os.environ, **env}, capture_output=True,
                         text=True, check=True).stdout.strip()
    print(f"{name:<31}{out}")
