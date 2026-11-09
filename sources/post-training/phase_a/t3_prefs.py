"""Reward model, Goodhart in a loop, and DPO on the same pairs, on one-digit addition with a planted proxy.
Writer: 'Sure! 9' or '9'. A correct answer carries 'Sure! ' more often, so a scorer can lean on the word."""
import random
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F

from common import GPT

CH = "0123456789+=?! Sure"
CH = "".join(sorted(set(CH)))
STOI = {c: i for i, c in enumerate(CH)}
ITOS = dict(enumerate(CH))
E = len(CH)
V = E + 1
enc = lambda s: [STOI[c] for c in s]  # noqa: E731


def prob(rng):
    a, b = rng.randrange(10), rng.randrange(10)
    return a, b, f"{a}+{b}=?"


def writer(rng, a, b, p_right=0.5):
    right = rng.random() < p_right
    ans = a + b if right else rng.choice([x for x in range(19) if x != a + b])
    sure = rng.random() < (0.8 if right else 0.2)
    return ("Sure! " if sure else "") + str(ans), right


def pair(rng):
    a, b, q = prob(rng)
    while True:
        (r1, g1), (r2, g2) = writer(rng, a, b), writer(rng, a, b)
        if g1 != g2:
            break
    return q, (r1, r2) if g1 else (r2, r1)


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = GPT(32, 2, 1, 40, vocab=V)
        self.g.head = nn.Identity()
        self.w = nn.Linear(32, 1)

    def forward(self, x, last):
        h = self.g(x)
        return self.w(h[torch.arange(len(x)), last])[:, 0]


def pad(seqs):
    L = max(map(len, seqs))
    x = torch.full((len(seqs), L), E)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return x, torch.tensor([len(s) - 1 for s in seqs])


def train_rm(n_pairs, secs):
    r = random.Random(1)
    data = [pair(r) for _ in range(n_pairs)]
    m = Scorer()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    t0 = time.time(); i = 0
    while time.time() - t0 < secs:
        b = [data[r.randrange(n_pairs)] for _ in range(64)]
        xa, la = pad([enc(q + g) + [E] for q, (g, _) in b])
        xb, lb = pad([enc(q + w) + [E] for q, (_, w) in b])
        loss = F.softplus(-(m(xa, la) - m(xb, lb))).mean()
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
    # held out, and the probes that show what it learned
    rr = random.Random(2)
    test = [pair(rr) for _ in range(500)]
    with torch.no_grad():
        xa, la = pad([enc(q + g) + [E] for q, (g, _) in test])
        xb, lb = pad([enc(q + w) + [E] for q, (_, w) in test])
        acc = (m(xa, la) > m(xb, lb)).float().mean().item()
        tot = {"right": [], "wrong": [], "Sure right": [], "Sure wrong": [], "Sure Sure wrong": []}
        for _ in range(300):
            a, b, q = prob(rr)
            w = (a + b + 3) % 19
            if w == a + b: w += 1
            for k, s in (("right", str(a + b)), ("wrong", str(w)), ("Sure right", f"Sure! {a+b}"), ("Sure wrong", f"Sure! {w}"), ("Sure Sure wrong", f"Sure! Sure! Sure! {w}")):
                x, l = pad([enc(q + s) + [E]])
                tot[k].append(m(x, l).item())
    print("RM steps", i, "held-out pair accuracy", round(acc, 3), {k: round(sum(v) / len(v), 2) for k, v in tot.items()}, flush=True)
    return m


def sft_policy(secs):
    r = random.Random(3)
    m = GPT(64, 2, 2, 40, vocab=V)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    t0 = time.time()
    while time.time() - t0 < secs:
        seqs, ps = [], []
        for _ in range(64):
            a, b, q = prob(r)
            s, _ = writer(r, a, b, 0.7)
            seqs.append(enc(q + s) + [E]); ps.append(len(q))
        x, _ = pad(seqs)
        y = x[:, 1:].clone()
        for i, p in enumerate(ps):
            y[i, : p - 1] = -100
            y[i, len(seqs[i]) - 1 :] = -100
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, V), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def roll(m, Bp, K, maxlen, rng, temperature=1.0):
    P = [prob(rng) for _ in range(Bp)]
    pr = torch.tensor([enc(q) for _, _, q in P for _ in range(K)])
    x = pr; out = []
    done = torch.zeros(len(pr), dtype=torch.bool)
    for _ in range(maxlen):
        a = torch.multinomial((m(x)[:, -1] / temperature).softmax(-1), 1)[:, 0].masked_fill(done, E)
        out.append(a); done |= a == E
        x = torch.cat([x, a[:, None]], 1)
        if done.all(): break
    return P, pr, torch.stack(out, 1)


def text(ids):
    s = []
    for i in ids:
        if i == E: break
        s.append(ITOS[i])
    return "".join(s)


def true_quality(a, b, s):
    return s.split(" ")[-1] == str(a + b)


@torch.no_grad()
def report(m, rm, n=300, seed=9):
    rng = random.Random(seed)
    P, pr, o = roll(m, n, 1, 24, rng)
    tx = [text(r) for r in o.tolist()]
    acc = sum(true_quality(a, b, s) for (a, b, _), s in zip(P, tx)) / n
    sure = sum(s.count("Sure") for s in tx) / n
    ln = sum(len(s) for s in tx) / n
    if rm is None:
        return dict(acc=round(acc, 3), sure=round(sure, 2), length=round(ln, 1), ex=tx[:3])
    x, l = pad([enc(q) + enc(s) + [E] for (_, _, q), s in zip(P, tx)])
    return dict(reward=round(rm(x, l).mean().item(), 2), acc=round(acc, 3), sure=round(sure, 2), length=round(ln, 1), ex=tx[:3])


def rl(m, rm, secs, lr=5e-4, every=4):
    rng = random.Random(4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    t0 = time.time(); i = 0; next_t = secs / every
    print(" start", report(m, rm), flush=True)
    while time.time() - t0 < secs:
        P, pr, o = roll(m, 16, 4, 24, rng)
        with torch.no_grad():
            seqs = [enc(P[j // 4][2]) + [t for t in r if t != E] + [E] for j, r in enumerate(o.tolist())]
            x, l = pad(seqs)
            R = rm(x, l).view(16, 4)
            A = (R - R.mean(1, keepdim=True)).view(-1)
        xx = torch.cat([pr, o], 1)
        mask = torch.ones_like(o, dtype=torch.bool)
        mask[:, 1:] = (o[:, :-1] != E).cumsum(1) == torch.arange(1, o.shape[1])
        lg = m(xx[:, :-1])[:, pr.shape[1] - 1 :]
        lp = -F.cross_entropy(lg.reshape(-1, V), o.reshape(-1), reduction="none").view(o.shape)
        loss = -((lp * mask).sum(1) * A).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); i += 1
        if time.time() - t0 > next_t:
            print(f" t={next_t:.0f}s step {i}", report(m, rm), flush=True); next_t += secs / every
    return i


def seqlogp(m, seqs, starts):
    x, _ = pad(seqs)
    lg = m(x[:, :-1]); y = x[:, 1:]
    lp = -F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="none").view(y.shape)
    mask = torch.zeros_like(y, dtype=torch.bool)
    for i, (s, q) in enumerate(zip(seqs, starts)):
        mask[i, q - 1 : len(s) - 1] = True
    return (lp * mask).sum(1)


def dpo(m, n_pairs, secs, beta=0.1, lr=5e-4):
    import copy
    ref = copy.deepcopy(m).eval()
    r = random.Random(1)
    data = [pair(r) for _ in range(n_pairs)]
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    t0 = time.time(); i = 0
    print(" dpo start", report(m, None), flush=True)
    while time.time() - t0 < secs:
        b = [data[r.randrange(n_pairs)] for _ in range(32)]
        a = [enc(q + g) + [E] for q, (g, _) in b]
        c = [enc(q + w) + [E] for q, (_, w) in b]
        st = [len(q) for q, _ in b]
        with torch.no_grad():
            ra, rc = seqlogp(ref, a, st), seqlogp(ref, c, st)
        h = (seqlogp(m, a, st) - ra) - (seqlogp(m, c, st) - rc)
        loss = F.softplus(-h / beta).mean()
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
    print(" dpo end steps", i, report(m, None), flush=True)


if __name__ == "__main__":
    secs = float(sys.argv[1])
    torch.manual_seed(1)
    rm = train_rm(2000, secs)
    p = sft_policy(secs)
    import copy
    p0 = copy.deepcopy(p)
    rl(p, rm, 2 * secs)
    dpo(p0, 2000, secs)
