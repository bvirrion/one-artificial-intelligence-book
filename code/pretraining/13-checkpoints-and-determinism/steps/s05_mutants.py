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


def run(stop=None, keep=("model", "optimizer", "step")):
    """The whole run. With stop, the process saves the parts of its state named in keep after update stop, and a new
    process loads them and finishes the run. Returns the model and the log."""
    log = {"loss": [], "step": []}
    model, opt, g = fresh()
    if stop is None:
        train(model, opt, g, 0, STEPS, log)
        return model, log
    train(model, opt, g, 0, stop, log)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": stop, "generator": g.get_state()}
    torch.save({k: state[k] for k in keep}, CKPT)
    model, opt, g = fresh()  # a new process
    saved = torch.load(CKPT)
    if "model" in saved:
        model.load_state_dict(saved["model"])
    if "optimizer" in saved:
        opt.load_state_dict(saved["optimizer"])
    if "generator" in saved:
        g.set_state(saved["generator"])
    train(model, opt, g, saved.get("step", 0), STEPS, log)
    return model, log


def restart_test(stop, keep):
    """True when stopping after update stop and resuming from keep ends with the straight run's exact weights."""
    return digest(run()[0]) == digest(run(stop, keep)[0])


ALL = ("model", "optimizer", "step", "generator")
model, straight = run()
target, target_loss = digest(model), full_loss(model, real_val)
print("left out      restart test   loss at 201   largest step 201-210   updates   held-out vs straight")
for missing in (None, *ALL):
    model, log = run(STOP, tuple(k for k in ALL if k != missing))
    passed, gap = digest(model) == target, full_loss(model, real_val) - target_loss
    print(f"{missing or 'nothing':<14}{'pass' if passed else 'FAIL':<15}{log['loss'][STOP]:8.2f}"
          f"{max(log['step'][STOP:STOP + 10]):17.3f}{len(log['loss']):14d}{gap:+15.4f}")
print(f"straight run  {'':<15}{straight['loss'][STOP]:8.2f}{max(straight['step'][STOP:STOP + 10]):17.3f}"
      f"{len(straight['loss']):14d}")
