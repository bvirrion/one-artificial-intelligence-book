"""The chapter's helper: a short real training run of the series' TinyGPT (d = 32) on the sample corpus, with its
config as a dict. The validation windows are split in two: `select` to choose between runs, `report` to report the
one chosen. on_eval(step, train, select, report) is called every `every` steps, and at the end."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import evaluate, split, windows

DEFAULT = {"lr": 3e-3, "seed": 1, "steps": 200, "batch": 32, "block": 32, "d": 32}
tok, tokens = load_sample()
train_data, val_data = split(tokens)
half = len(val_data) // 2
select_data, report_data = val_data[:half], val_data[half:]


def fresh(config):
    torch.manual_seed(config["seed"])
    model = TinyGPT(tok.vocab_size, d=config["d"], block_size=config["block"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    return model, opt, torch.Generator().manual_seed(config["seed"] + 1)


def losses(model, block):
    with torch.no_grad():
        return evaluate(model, select_data, block)[0], evaluate(model, report_data, block)[0]


def train(config, on_eval=None, every=50, start=0, state=None, stop_at=None, before=None):
    """Train from `start` (with `state` = (model, opt, generator) when resuming) to config["steps"]; stop early,
    without a final evaluation, before step `stop_at`. before(step, model, opt, generator), if given, is called at the
    top of every step, where a checkpoint belongs. Returns (model, opt, generator)."""
    c = {**DEFAULT, **config}
    model, opt, g = state or fresh(c)
    for step in range(start, c["steps"]):
        if step == stop_at:
            return model, opt, g
        if before:
            before(step, model, opt, g)
        x, y = windows(train_data, torch.randint(len(train_data) - c["block"] - 1, (c["batch"],), generator=g),
                       c["block"])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if on_eval and step % every == 0:
            on_eval(step, loss.item(), *losses(model, c["block"]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    if on_eval:
        on_eval(c["steps"], loss.item(), *losses(model, c["block"]))
    return model, opt, g
