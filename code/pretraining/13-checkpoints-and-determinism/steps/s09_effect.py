import random

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from lab.shards import ShardStream, read_manifest, write_shards
from torch import nn

corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
STEPS, STOP = 1_000, 100  # a longer run, stopped every 100 updates
CKPT = cache_dir() / "pretraining-13" / "ckpt.pt"
CKPT.parent.mkdir(parents=True, exist_ok=True)
SHARDS = cache_dir() / "pretraining-13" / "shards"
if not (SHARDS / "manifest.json").exists():  # the base corpus's training text, one domain per shard of 32,768 tokens
    write_shards(load_documents("base", "train"), SHARDS, 32_768, corpus.tok)
manifest = read_manifest(SHARDS)
WEIGHTS = manifest.domains()  # each domain in proportion to its tokens


def fresh(seed=1):
    """What a process builds when it starts: G2, its AdamW, and the stream that reads its batches."""
    torch.manual_seed(seed)
    model = GPT(G2)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=8e-3)
    return model, opt, ShardStream(manifest, WEIGHTS, seed=seed, buffer=1024)


def train(model, opt, stream, first, last, log):
    """Updates first to last - 1 of the run; log gets each update's training loss and the size of its step."""
    for step in range(first, last):
        before = torch.cat([p.detach().flatten() for p in model.parameters()])
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, STEPS, 50, 8e-3)
        x, y = stream.batch(G2.block_size, 16)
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
    model, opt, stream = fresh()
    if stop is None:
        train(model, opt, stream, 0, STEPS, log)
        return model, log
    train(model, opt, stream, 0, stop, log)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": stop, "stream": stream.state()}
    torch.save({k: state[k] for k in keep}, CKPT)
    model, opt, stream = fresh()  # a new process
    saved = torch.load(CKPT)
    if "model" in saved:
        model.load_state_dict(saved["model"])
    if "optimizer" in saved:
        opt.load_state_dict(saved["optimizer"])
    if "stream" in saved:
        stream.load_state(saved["stream"])
    train(model, opt, stream, saved.get("step", 0), STEPS, log)
    return model, log


def preempted(every, keep):
    """The run, stopped after every `every` updates; each time a new process loads the parts of the state in keep."""
    log = {"loss": [], "step": []}
    model, opt, stream = fresh()
    for start in range(0, STEPS, every):
        train(model, opt, stream, start, start + every, log)
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": start + every,
                 "stream": stream.state()}
        torch.save({k: state[k] for k in keep}, CKPT)
        model, opt, stream = fresh()  # a new process
        saved = torch.load(CKPT)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        if "stream" in saved:
            stream.load_state(saved["stream"])
    return model


val = {}
for domain, _, text in load_documents("base", "val"):
    val.setdefault(domain, []).extend(corpus.tok.encode(text + "\n\n"))
val = {d: torch.tensor(ids[:16_384]) for d, ids in val.items()}
print("1,000 updates, a new process every 100   held-out   " + "".join(f"{d:>10}" for d in val))
for name, keep in (("stream state kept", ("model", "optimizer", "step", "stream")),
                   ("stream state lost", ("model", "optimizer", "step"))):
    model = preempted(STOP, keep)
    losses = "".join(f"{full_loss(model, v):10.4f}" for v in val.values())
    print(f"{name:<40}{full_loss(model, real_val):9.4f}   {losses}")
