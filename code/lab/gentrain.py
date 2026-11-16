"""A training loop for generative models, with an exponential moving average (Book 12).

loss_fn(model, x, cond, generator) -> a scalar tensor. diffusion_objective and flow_objective
build one from lab.diffusion and lab.flowmatch. data is a tensor x, a pair (x, cond) with cond a
tensor or a lab.denoisers.Context, or a function (n, generator) -> (x, cond) for data drawn
fresh at each step. Every draw (batches, times, noise) comes from one generator seeded by seed,
so a run is a function of its arguments; the global random state is left alone.
"""
import copy

import torch

from lab.denoisers import take


class EMA:
    """A copy of a model whose weights follow it: w_ema <- decay w_ema + (1 - decay) w."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters(), strict=True):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers(), strict=True):
            e.copy_(b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state):
        self.model.load_state_dict(state)


def diffusion_objective(schedule, **kw):
    """loss_fn for train_steps: lab.diffusion.diffusion_loss with these keyword arguments."""
    from lab.diffusion import diffusion_loss

    def loss_fn(model, x, cond, generator):
        return diffusion_loss(model, schedule, x, generator, cond=cond, **kw)
    return loss_fn


def flow_objective(**kw):
    """loss_fn for train_steps: lab.flowmatch.fm_loss with these keyword arguments."""
    from lab.flowmatch import fm_loss

    def loss_fn(model, x, cond, generator):
        return fm_loss(model, x, generator, cond=cond, **kw)
    return loss_fn


def batches(data, batch, generator):
    """One batch (x, cond), drawn with replacement from data, or from data(batch, generator)."""
    if callable(data):
        return data(batch, generator)
    x, cond = data if isinstance(data, tuple) else (data, None)
    idx = torch.randint(0, len(x), (batch,), generator=generator)
    return x[idx], take(cond, idx)


def train_steps(model, loss_fn, data, steps, batch=128, lr=2e-4, seed=0, ema_decay=None,
                clip=1.0, warmup=0, weight_decay=0.0, log=None, log_every=100):
    """Train with AdamW for `steps` steps; the learning rate rises linearly over `warmup` steps.

    Gradients are clipped to norm `clip` (None: no clipping). log(step, loss), if given, is
    called every log_every steps and at the last. Returns {"losses": [float per step],
    "ema": EMA or None}.
    """
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ema = EMA(model, ema_decay) if ema_decay else None
    losses = []
    model.train()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / warmup) if warmup else lr
        x, cond = batches(data, batch, generator)
        loss = loss_fn(model, x, cond, generator)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if ema is not None:
            ema.update(model)
        losses.append(float(loss.detach()))
        if log is not None and (step % log_every == 0 or step == steps):
            log(step, losses[-1])
    model.eval()
    return {"losses": losses, "ema": ema}
