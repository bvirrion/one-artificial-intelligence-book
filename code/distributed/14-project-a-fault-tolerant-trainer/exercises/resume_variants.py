"""Exercises 3 and 4: stop one process at step 300, resume with part of the state missing. Prints what they quote."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

STEPS, STOP = 600, 300
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def fresh():
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    return model, opt, torch.Generator().manual_seed(2)


def steps(model, opt, g, first, last):
    for _ in range(first, last):
        x, y = global_batch(train_data, g, 1, 32, 32, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def run(keep_opt=True, keep_generator=True, saved_step=STOP):
    model, opt, g = fresh()
    steps(model, opt, g, 0, STOP)
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state()}
    model, opt, g = fresh()
    model.load_state_dict(state["model"])
    if keep_opt:
        opt.load_state_dict(state["opt"])
    if keep_generator:
        g.set_state(state["generator"])
    steps(model, opt, g, saved_step, STEPS)
    return evaluate(model, val_data, 32)[0], digest(model)


model, opt, g = fresh()
steps(model, opt, g, 0, STEPS)
unbroken = digest(model)
print(f"unbroken              val {evaluate(model, val_data, 32)[0]:.3f}  weights {unbroken}")
VARIANTS = (("everything", {}), ("no optimiser", {"keep_opt": False}), ("no generator", {"keep_generator": False}),
            ("neither", {"keep_opt": False, "keep_generator": False}), ("step off by one", {"saved_step": STOP - 1}))
for name, kwargs in VARIANTS:
    val, weights = run(**kwargs)
    print(f"{name:21s} val {val:.3f}  weights {weights}  identical {weights == unbroken}")
