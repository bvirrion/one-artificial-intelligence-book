"""Seeded tiny language-model runs behind the answers of Book 21, chapter 6, each staging one symptom of a training
log with its cause: a data loader that restarts on resume, a schedule that restarts, a batch that doubles, a
learning-rate cut, a learning rate too high, logits that drift, a perturbation that grows. Also the numerics of
bfloat16 weights, sums and losses, and fully masked attention rows.

The model is lab.gpt's GPT with width 64, 4 heads, 2 blocks and 64 positions, trained with AdamW on the base corpus
tokenised by the frozen 512-token table, 16 windows a step, on one CPU thread."""
import copy
import math
from functools import cache, lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

V, D, H, BLOCKS, T = 512, 64, 4, 2, 64
STEPS, WARMUP, LR = 160, 16, 3e-3


@lru_cache(maxsize=1)
def corpus():
    return load_corpus()


def lr_at(step, total=STEPS, warmup=WARMUP, peak=LR, floor=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def make(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(V, D, H, BLOCKS, T))


def step_once(model, opt, x, y, lr, zloss=0.0, clip=None):
    for g in opt.param_groups:
        g["lr"] = lr
    logits = model(x)
    ce = F.cross_entropy(logits.view(-1, V), y.view(-1))
    logz = torch.logsumexp(logits.float(), -1)
    loss = ce + zloss * (logz**2).mean()
    opt.zero_grad()
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf")))
    opt.step()
    return float(ce.detach()), norm, float(logz.detach().mean()), float(logits.detach().abs().max())


def run(steps=STEPS, seed=0, data_seed=0, peak=LR, schedule="cosine", batch_size=16, events=(), zloss=0.0,
        weight_decay=0.1, clip=None, perturb=0.0):
    """Train and log every step. events: (step, kind, value) with kind "resume_replay" (the data generator restarts
    from its seed), "resume_reseed" (the generator is seeded afresh with value), "resume_schedule" (the schedule's
    step counter restarts at 0), "batch" (the batch size becomes value), "cut" (the rate is multiplied by value from
    that step on), or "resume_exact" (model, optimiser and generator are saved and restored)."""
    tr = corpus().train
    model = make(seed)
    if perturb:
        with torch.no_grad():
            model.head.weight[0, 0] += perturb
    opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(data_seed)
    ev = {s: (k, v) for s, k, v in events}
    log = {"loss": [], "norm": [], "logz": [], "maxlogit": [], "lr": []}
    offset, scale, bs = 0, 1.0, batch_size
    for s in range(steps):
        if s in ev:
            kind, value = ev[s]
            if kind == "resume_replay":
                gen = torch.Generator().manual_seed(data_seed)
            elif kind == "resume_reseed":
                gen = torch.Generator().manual_seed(int(value))
            elif kind == "resume_schedule":
                offset = s
            elif kind == "batch":
                bs = int(value)
            elif kind == "cut":
                scale = value
            elif kind == "resume_exact":
                state = copy.deepcopy((model.state_dict(), opt.state_dict(), gen.get_state()))
                model = make(seed + 99)
                opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=weight_decay)
                model.load_state_dict(state[0])
                opt.load_state_dict(state[1])
                gen = torch.Generator()
                gen.set_state(state[2])
        lr = (lr_at(s - offset, peak=peak) if schedule == "cosine" else peak) * scale
        x, y = batch(tr, T, bs, gen)
        ce, norm, logz, mx = step_once(model, opt, x, y, lr, zloss, clip)
        for k, v in zip(("loss", "norm", "logz", "maxlogit", "lr"), (ce, norm, logz, mx, lr), strict=True):
            log[k].append(v)
    log["model"] = model
    return log


@cache
def cached(**kw):
    return run(**kw)


def get(name):
    """The chapter's named runs."""
    table = {
        "base": {},
        "replay": {"events": ((120, "resume_replay", 0),)},
        "schedule": {"events": ((180, "resume_schedule", 0),)},
        "exact": {"events": ((80, "resume_exact", 0),)},
        "reseed": {"events": ((80, "resume_reseed", 7),)},
        "batch": {"schedule": "constant", "peak": 1e-3, "events": ((120, "batch", 64),)},
        "constant": {"schedule": "constant", "peak": 1e-3},
        "cut": {"schedule": "constant", "peak": 1e-3, "events": ((160, "cut", 0.25),)},
        "high": {"peak": 3e-2},
        "low": {"peak": 3e-4},
        "nowd": {"weight_decay": 0.0, "schedule": "constant", "peak": 1e-2},
        "zloss": {"weight_decay": 0.0, "schedule": "constant", "peak": 1e-2, "zloss": 1e-3},
        "perturb": {"perturb": 1e-6},
    }
    kw = table[name]
    return cached(**{k: v for k, v in kw.items()})


def mean(xs, a, b):
    return float(np.mean(xs[a:b]))


def sd(xs, a, b):
    return float(np.std(xs[a:b], ddof=1))


def detrended_sd(xs, a, b):
    """Standard deviation of the step-to-step differences over sqrt 2: noise without the downward trend."""
    d = np.diff(np.asarray(xs[a:b]))
    return float(np.std(d, ddof=1) / math.sqrt(2))


# ---------------------------------------------------------------- plateaus of the corpus
def plateaus():
    c = corpus()
    tr, va = c.train, c.val
    cnt = torch.bincount(tr, minlength=V).double()
    p = cnt / cnt.sum()
    uni = float(-(torch.bincount(va, minlength=V).double() * (p + 1e-12).log()).sum() / len(va))
    big = torch.zeros(V, V, dtype=torch.float64)
    big.index_put_((tr[:-1], tr[1:]), torch.ones(len(tr) - 1, dtype=torch.float64), accumulate=True)
    pb = (big + 0.1) / (big + 0.1).sum(1, keepdim=True)
    bi = float(-pb[va[:-1], va[1:]].log().mean())
    return math.log(V), uni, bi


def first_below(xs, level, window=10):
    """First step at which the mean of the last `window` losses is below level."""
    for i in range(window, len(xs) + 1):
        if np.mean(xs[i - window:i]) < level:
            return i - 1
    return None


# ---------------------------------------------------------------- gradient noise
def grad_sq_norms(model, sizes=(16, 128), draws=8, seed=5):
    tr = corpus().train
    out = {}
    for b in sizes:
        gen = torch.Generator().manual_seed(seed)
        vals = []
        for _ in range(draws):
            x, y = batch(tr, T, b, gen)
            model.zero_grad()
            F.cross_entropy(model(x).view(-1, V), y.view(-1)).backward()
            vals.append(sum(float((p.grad**2).sum()) for p in model.parameters() if p.grad is not None))
        out[b] = float(np.mean(vals))
    model.zero_grad()
    return out


def noise_scale(g_small, g_big, b_small=16, b_big=128):
    """From E|g_B|^2 = |G|^2 + tr(S)/B at two batch sizes (in windows): |G|^2, tr(S) and B_noise = tr(S)/|G|^2."""
    trs = (g_small - g_big) / (1 / b_small - 1 / b_big)
    g2 = g_big - trs / b_big
    return g2, trs, trs / g2


# ---------------------------------------------------------------- loss by position
def loss_by_position(model, n=64, seed=3):
    va = corpus().val
    gen = torch.Generator().manual_seed(seed)
    x, y = batch(va, T, n, gen)
    with torch.no_grad():
        ce = F.cross_entropy(model(x).view(-1, V), y.view(-1), reduction="none").view(n, T)
    return ce.mean(0).numpy()


# ---------------------------------------------------------------- numerics
def bf16_round(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.bfloat16))


def bf16_update(w: float, u: float) -> float:
    """What a bfloat16 weight w becomes after w - u, in bfloat16."""
    return float(torch.tensor(w, dtype=torch.bfloat16) - torch.tensor(u, dtype=torch.bfloat16))


def bf16_running_sum(values) -> float:
    acc = torch.tensor(0.0, dtype=torch.bfloat16)
    for v in values:
        acc = acc + torch.tensor(v, dtype=torch.bfloat16)
    return float(acc)


def bf16_ce_error(scale=10.0, n=2000, vocab=V, seed=0, offset=0.0):
    """Mean absolute error of cross-entropy computed from logits rounded to bfloat16, against float32, for random
    logits of standard deviation `scale` plus a common offset."""
    g = torch.Generator().manual_seed(seed)
    z = scale * torch.randn(n, vocab, generator=g) + offset
    y = torch.randint(vocab, (n,), generator=g)
    exact = F.cross_entropy(z, y, reduction="none")
    rounded = F.cross_entropy(z.to(torch.bfloat16).float(), y, reduction="none")
    return float((exact - rounded).abs().mean())


def softmax_entropy(scale, keys=64, rows=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = scale * torch.randn(rows, keys, generator=g)
    p = torch.softmax(z, -1)
    return float(-(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean())


def masked_row():
    scores = torch.full((1, 4), float("-inf"))
    return torch.softmax(scores, -1)


def bf16_ce_bias(scale=10.0, n=2000, vocab=V, seed=0, offset=0.0):
    """Signed mean and per-token standard deviation of the bfloat16 cross-entropy error, same draw as bf16_ce_error:
    the signed errors mostly cancel in a batch mean."""
    g = torch.Generator().manual_seed(seed)
    z = scale * torch.randn(n, vocab, generator=g) + offset
    y = torch.randint(vocab, (n,), generator=g)
    err = F.cross_entropy(z.to(torch.bfloat16).float(), y, reduction="none") - F.cross_entropy(z, y, reduction="none")
    return float(err.mean()), float(err.std())


def bf16_sum_path(x=2.3, n=1000):
    """The bfloat16 running sum after each addition."""
    acc, step, out = torch.tensor(0.0, dtype=torch.bfloat16), torch.tensor(x, dtype=torch.bfloat16), []
    for _ in range(n):
        acc = acc + step
        out.append(float(acc))
    return out
