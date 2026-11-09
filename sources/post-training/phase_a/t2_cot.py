"""Chain of thought and verifiable rewards on two- and three-digit addition. Small model from scratch.
Direct: '47+38=' -> '85'. Worked: '47+38=' -> '7+8=15;4+3+1=8;85'. The grader reads what follows the last ';' (or everything)."""
import random
import sys
import time
import torch
from torch.nn import functional as F

from common import GPT, END, sample

CH = "0123456789+=;"
ITOS = {i: c for i, c in enumerate(CH)}
STOI = {c: i for i, c in enumerate(CH)}
E = len(CH)   # end
V = E + 1


def enc(s):
    return [STOI[c] for c in s]


def worked(a, b, digits):
    parts, c = [], 0
    A, B = str(a).zfill(digits)[::-1], str(b).zfill(digits)[::-1]
    for i in range(digits):
        x, y = int(A[i]), int(B[i])
        s = x + y + c
        t = f"{x}+{y}+{c}={s}" if c else f"{x}+{y}={s}"
        parts.append(t)
        c = s // 10
    return ";".join(parts) + ";" + str(a + b)


def make(rng, digits, style):
    lo, hi = 10 ** (digits - 1), 10**digits
    a, b = rng.randrange(lo, hi), rng.randrange(lo, hi)
    p = f"{a}+{b}="
    r = worked(a, b, digits) if style == "worked" else str(a + b)
    return a, b, enc(p), enc(r) + [E]


def batch(rng, digits, B, styles):
    seqs = [make(rng, digits, rng.choice(styles)) for _ in range(B)]
    L = max(len(s[2]) + len(s[3]) for s in seqs)
    x = torch.full((B, L - 1), E)
    y = torch.full((B, L - 1), -100)
    for i, (_, _, p, r) in enumerate(seqs):
        s = torch.tensor(p + r)
        x[i, : len(s) - 1] = s[:-1]
        y[i, len(p) - 1 : len(s) - 1] = s[len(p) :]
    return x, y


def grade(a, b, ids):
    if E in ids:
        ids = ids[: ids.index(E)]
    s = "".join(ITOS[i] for i in ids)
    return s.split(";")[-1] == str(a + b), s


@torch.no_grad()
def rollout(m, rng, digits, Bp, K, maxlen, greedy=False):
    prob = [make(rng, digits, "direct")[:3] for _ in range(Bp)]
    prompts = [p for _, _, p in prob for _ in range(K)]
    x = torch.tensor(prompts)
    out = []
    done = torch.zeros(len(prompts), dtype=torch.bool)
    for _ in range(maxlen):
        lg = m(x[:, -m.T :])[:, -1]
        a = lg.argmax(-1) if greedy else torch.multinomial(lg.softmax(-1), 1)[:, 0]
        a = a.masked_fill(done, E)
        out.append(a)
        done |= a == E
        x = torch.cat([x, a[:, None]], 1)
        if done.all():
            break
    return prob, torch.tensor(prompts), torch.stack(out, 1)


@torch.no_grad()
def evaluate(m, digits, n=400, seed=99, maxlen=None):
    rng = random.Random(seed)
    maxlen = maxlen or 8 * digits + 6
    prob, _, o = rollout(m, rng, digits, n, 1, maxlen, greedy=True)
    ok = sum(grade(a, b, r)[0] for (a, b, _), r in zip(prob, o.tolist()))
    wk = sum(";" in grade(a, b, r)[1] for (a, b, _), r in zip(prob, o.tolist()))
    return ok / n, wk / n


@torch.no_grad()
def stoch(m, digits, n=400, seed=98):
    rng = random.Random(seed)
    prob, _, o = rollout(m, rng, digits, n, 1, 8 * digits + 6)
    gr = [grade(a, b, r) for (a, b, _), r in zip(prob, o.tolist())]
    return sum(g[0] for g in gr) / n, sum(";" in g[1] for g in gr) / n


def sft(m, digits, styles, secs, lr=2e-3, B=32, seed=1):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    t0 = time.time(); i = 0
    while time.time() - t0 < secs:
        x, y = batch(rng, digits, B, styles)
        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
    return i, loss.item()


def rlvr(m, digits, secs, baseline="group", lr=3e-4, Bp=16, K=4, seed=5, every=20):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    t0 = time.time(); i = 0
    maxlen = 8 * digits + 6
    while time.time() - t0 < secs:
        prob, pr, o = rollout(m, rng, digits, Bp, K, maxlen)
        R = []
        for j, r in enumerate(o.tolist()):
            a, b, _ = prob[j // K]
            R.append(float(grade(a, b, r)[0]))
        R = torch.tensor(R)
        if baseline == "group":
            G = R.view(Bp, K)
            A = (G - G.mean(1, keepdim=True)).view(-1)
        elif baseline == "mean":
            A = R - R.mean()
        else:
            A = R
        x = torch.cat([pr, o], 1)
        mask = torch.ones_like(o, dtype=torch.bool)
        mask[:, 1:] = (o[:, :-1] != E).cumsum(1) == torch.arange(1, o.shape[1])
        lg = m(x[:, :-1])[:, pr.shape[1] - 1 :]
        lp = -F.cross_entropy(lg.reshape(-1, V), o.reshape(-1), reduction="none").view(o.shape)
        loss = -((lp * mask).sum(1) * A).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); i += 1
        if i % every == 0:
            print(f"  rl step {i} t={time.time()-t0:.0f}s batch reward {R.mean():.3f} {stoch(m, digits, 200)}", flush=True)
    return i


if __name__ == "__main__":
    digits = int(sys.argv[1]); secs = float(sys.argv[2])
    torch.manual_seed(7)
    for style in (["direct"], ["worked"]):
        m = GPT(64, 2, 2, 64, vocab=V)
        i, l = sft(m, digits, style, secs)
        print(style, "steps", i, f"loss {l:.3f}", "greedy acc, share worked", evaluate(m, digits), flush=True)
    m = GPT(64, 2, 2, 64, vocab=V)
    i, l = sft(m, digits, ["direct", "worked"], secs)
    print("mix", "steps", i, f"loss {l:.3f}", "greedy", evaluate(m, digits), "sampled", stoch(m, digits), flush=True)
        n = rlvr(m, digits, secs)
    print("after RLVR", n, "greedy", evaluate(m, digits), "sampled", stoch(m, digits), flush=True)
