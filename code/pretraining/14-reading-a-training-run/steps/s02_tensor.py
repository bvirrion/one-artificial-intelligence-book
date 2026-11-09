import ctypes
import resource
import subprocess
import sys

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from torch import nn


def mib(field):
    """The process's virtual size (field 0) or resident set (field 1), in MiB."""
    return int(open("/proc/self/statm").read().split()[field]) * 4096 / 2**20


def child(keep, steps):
    """Updates of G3 under a cap of 1 GiB above the memory the process holds when it starts. Each update's
    loss goes into a list: as a number, as the tensor itself, or as a detached tensor, which carries no graph."""
    corpus = load_corpus("base")
    G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
    torch.manual_seed(1)
    model = GPT(G3)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3)
    g = torch.Generator().manual_seed(1)
    cap = int(mib(0) + 1024) * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    losses = []
    for step in range(steps):
        x, y = batch(corpus.train, G3.block_size, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append({"number": loss.item(), "tensor": loss, "detached": loss.detach()}[keep])
        if (step + 1) % 200 == 0:
            print(f"update {step + 1:4d}: {mib(1):5.0f} MiB resident", flush=True)
    before = mib(1)
    ctypes.CDLL("libc.so.6").malloc_trim(0)  # ask the allocator to hand its free pages back
    print(f"done; after malloc_trim {before:.0f} -> {mib(1):.0f} MiB", flush=True)


if sys.argv[1:2] == ["child"]:
    child(sys.argv[2], int(sys.argv[3]))
    sys.exit()
for keep, steps in (("number", 2000), ("tensor", 2000), ("detached", 2000), ("detached", 400)):
    out = subprocess.run([sys.executable, __file__, "child", keep, str(steps)], capture_output=True, text=True)
    print(f"losses kept as {keep}, {steps} updates, exit code {out.returncode}")
    print("  " + out.stdout.strip().replace("\n", "\n  "))
    if out.returncode:
        print("  " + out.stderr.strip().splitlines()[-1].split("DefaultCPUAllocator: ")[-1])
