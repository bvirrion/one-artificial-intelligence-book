import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.runlog import HookStats, RunLog, band, ema, excursion, read_log
from lab.schedules import warmup_cosine
from torch import nn

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
STEPS, PEAK = 1000, 8e-3
LOGS = cache_dir() / "pretraining-14"


def run(path, seed, spikes=None):
    """G2 for 1,000 updates of the book's recipe, logged with lab.runlog; spikes: {update: factor on its rate}."""
    torch.manual_seed(seed)
    model = GPT(G2)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=PEAK)
    g = torch.Generator().manual_seed(seed)
    hooks = HookStats(model)
    with RunLog(path) as log:
        for step in range(STEPS):
            lr = warmup_cosine(step, STEPS, 50, PEAK, min_lr=PEAK / 10) * (spikes or {}).get(step, 1)
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batch(corpus.train, G2.block_size, 16, g)
            hooks.on = (step + 1) % 100 == 0
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            w = model.blocks[0].attention.query.weight
            before = w.detach().clone()
            opt.step()
            ratio = ((w.detach() - before).norm() / before.norm()).item()
            log.log(step, loss=loss.item(), lr=lr, norm=norm, ratio_per_lr=ratio / lr, **hooks.pop())
    hooks.remove()
    return read_log(path)


def views(log):
    return {"smoothed loss": ema(log["loss"], 0.99), "norm": ema(log["norm"], 0.9),
            "ratio / lr": ema(log["ratio_per_lr"], 0.9)}


healthy = [views(run(LOGS / f"s13_seed{s}.jsonl", s)) for s in range(1, 6)]
print("run                metric           largest excursion   updates beyond one width")
for name, log in (("seed 6", run(LOGS / "s13_seed6.jsonl", 6)),
                  ("seed 6, spiked", run(LOGS / "s13_spiked.jsonl", 6, {600: 40.0}))):
    for metric, x in views(log).items():
        e = excursion(x, *band(healthy, metric)[::2])[100:]  # after warmup
        print(f"{name:<19}{metric:<17}{e.max():12.2f} at {int(e.argmax()) + 101:4d}{int((e > 1).sum()):19d}")
