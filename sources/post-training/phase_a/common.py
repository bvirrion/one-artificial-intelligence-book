"""Phase A scratch for Book 9 only: a stand-in for Book 5's proposed lab/gpt.py, chat tokens and tiny tasks.
Not printed anywhere. The real lab modules replace all of this after the sync."""
import os
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from lab.data import load_sample  # noqa: E402

SCRATCH = os.environ.get("BOOK9_SCRATCH", "/tmp/book9-phase-a")
torch.set_num_threads(1)
USER, ASSIST, END, PAD = 512, 513, 514, 515
VOCAB = 528


class Block(nn.Module):
    def __init__(self, d, h, T):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(z.transpose(1, 2).reshape(B, T, d))
        return x + self.ff(self.n2(x))


class GPT(nn.Module):
    def __init__(self, d=128, h=4, N=4, T=128, vocab=VOCAB):
        super().__init__()
        self.T = T
        self.token = nn.Embedding(vocab, d)
        self.position = nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block(d, h, T) for _ in range(N))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def pretrain(model, steps, B, T, lr=2e-3, seed=1, log=500):
    torch.manual_seed(seed)
    tok, ids = load_sample()
    n = int(len(ids) * 0.9)
    tr, va = ids[:n], ids[n:]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.time()
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (i + 1) / 100) * (0.5 + 0.5 * torch.cos(torch.tensor(3.14159 * i / steps)).item())
        s = torch.randint(len(tr) - T - 1, (B,))
        x = torch.stack([tr[j : j + T] for j in s])
        y = torch.stack([tr[j + 1 : j + T + 1] for j in s])
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % log == 0:
            with torch.no_grad():
                s = torch.arange(0, len(va) - T - 1, (len(va) - T - 1) // 128)[:128]
                vx = torch.stack([va[j : j + T] for j in s])
                vy = torch.stack([va[j + 1 : j + T + 1] for j in s])
                vl = F.cross_entropy(model(vx).reshape(-1, VOCAB), vy.reshape(-1)).item()
            print(f"step {i+1} train {loss.item():.3f} val {vl:.3f} t {time.time()-t0:.0f}s", flush=True)
    return tok


@torch.no_grad()
def sample(model, prompts, n, greedy=False, temperature=1.0, gen=None):
    """prompts: list of id lists, batched by equal length so that no padding is seen."""
    res = torch.full((len(prompts), n), END, dtype=torch.long)
    buckets = {}
    for i, p in enumerate(prompts):
        buckets.setdefault(len(p), []).append(i)
    for L, idx in buckets.items():
        x = torch.tensor([prompts[i] for i in idx])
        done = torch.zeros(len(idx), dtype=torch.bool)
        for t in range(n):
            logits = model(x[:, -model.T :])[:, -1]
            if greedy:
                a = logits.argmax(-1)
            else:
                a = torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen)[:, 0]
            a = a.masked_fill(done, END)
            res[idx, t] = a
            done = done | (a == END)
            x = torch.cat([x, a[:, None]], 1)
            if done.all():
                break
    return res


NOUNS = "kelp star acid moss gene wave iron rock cell atom leaf salt rain gold lens tide bone seed coal wind ice sand clay fern moon pine oak ash".split()


def task(rng, fam=None):
    fam = fam or rng.choice(["echo", "first", "last", "add", "plural", "yesno"])
    if fam == "echo":
        w = rng.choice(NOUNS)
        return fam, f"Repeat: {w}", w
    if fam == "first":
        w = rng.choice(NOUNS)
        return fam, f"First letter of {w}?", w[0]
    if fam == "last":
        a, b, c = rng.sample(NOUNS, 3)
        return fam, f"Last word: {a} {b} {c}", c
    if fam == "add":
        a, b = rng.randrange(10), rng.randrange(10)
        return fam, f"What is {a} + {b}?", str(a + b)
    if fam == "plural":
        w = rng.choice(NOUNS)
        return fam, f"Plural of {w}?", w + "s"
    if fam == "yesno":
        a = rng.randrange(10)
        b = rng.randrange(10)
        return fam, f"Is {a} more than {b}?", "Yes" if a > b else "No"
    raise ValueError(fam)


def render(tok, q, a=None):
    p = [USER] + tok.encode(q) + [ASSIST]
    return p if a is None else (p, tok.encode(a) + [END])


def batch_sup(tok, examples, B, g):
    idx = [g.randrange(len(examples)) for _ in range(B)]
    seqs = []
    for i in idx:
        _, q, a = examples[i]
        p, r = render(tok, q, a)
        seqs.append((p, r))
    L = max(len(p) + len(r) for p, r in seqs)
    x = torch.full((B, L - 1), PAD)
    y = torch.full((B, L - 1), -100)
    for i, (p, r) in enumerate(seqs):
        s = torch.tensor(p + r)
        x[i, : len(s) - 1] = s[:-1]
        y[i, len(p) - 1 : len(s) - 1] = s[len(p) :]
    return x, y


@torch.no_grad()
def score(model, tok, examples, n_new=8):
    """exact match, stop rate per family on greedy output."""
    by = {}
    prompts = [render(tok, q) for _, q, _ in examples]
    out = sample(model, prompts, n_new, greedy=True)
    for (fam, _, a), o in zip(examples, out.tolist()):
        stop = END in o
        o = o[: o.index(END)] if stop else o
        o = [t for t in o if t < 512]
        ok = tok.decode(o) == a
        r = by.setdefault(fam, [0, 0, 0])
        r[0] += ok
        r[1] += stop
        r[2] += 1
    tot = [sum(v[i] for v in by.values()) for i in range(3)]
    s = " ".join(f"{k}={v[0]/v[2]:.2f}" for k, v in sorted(by.items()))
    return tot[0] / tot[2], tot[1] / tot[2], s
