import random

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from torch import nn

corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
STEPS, STOP = 400, 200  # the run, and the update after which it is stopped
CKPT = cache_dir() / "pretraining-13" / "ckpt.pt"
CKPT.parent.mkdir(parents=True, exist_ok=True)


def fresh(seed=1):
    """What a process builds when it starts: G2, its AdamW, and the generator that draws its batches."""
    torch.manual_seed(seed)
    model = GPT(G2)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=8e-3)
    return model, opt, torch.Generator().manual_seed(seed)


def train(model, opt, g, first, last, log):
    """Updates first to last - 1 of the run; log gets each update's training loss and the size of its step."""
    for step in range(first, last):
        before = torch.cat([p.detach().flatten() for p in model.parameters()])
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, STEPS, 50, 8e-3)
        x, y = batch(corpus.train, G2.block_size, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        log["loss"].append(loss.item())
        log["step"].append((torch.cat([p.detach().flatten() for p in model.parameters()]) - before).norm().item())


straight = {"loss": [], "step": []}
model, opt, g = fresh()
train(model, opt, g, 0, STEPS, straight)
print(f"straight run:  held-out {full_loss(model, real_val):.4f}, fingerprint {digest(model)}")

resumed = {"loss": [], "step": []}
model, opt, g = fresh()
train(model, opt, g, 0, STOP, resumed)
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": STOP}, CKPT)
model, opt, g = fresh()  # a new process
saved = torch.load(CKPT)
model.load_state_dict(saved["model"])
opt.load_state_dict(saved["optimizer"])
train(model, opt, g, saved["step"], STEPS, resumed)
print(f"resumed run:   held-out {full_loss(model, real_val):.4f}, fingerprint {digest(model)}")
print("update                   196    197    198    199    200    201    202    203    204    205")
for name, log in (("straight", straight), ("resumed", resumed)):
    print(f"{name:<9} training loss " + " ".join(f"{v:6.2f}" for v in log["loss"][195:205]))
    print(f"{'':<9} step size     " + " ".join(f"{v:6.3f}" for v in log["step"][195:205]))
