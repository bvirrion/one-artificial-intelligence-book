"""Second point for held-out words: with many distinct training words, does copying appear, and does pretraining help now?"""
import random
import re
import sys
import time
import torch
from torch.nn import functional as F
import common
from common import GPT, SCRATCH, batch_sup, load_sample, score, task, ROOT

which = sys.argv[1]; secs = float(sys.argv[2])
cfg = dict(small=(64, 2, 2, 64), base=(128, 4, 4, 128))[which]
tok, _ = load_sample()
text = open(f"{ROOT}/data/language-models/one_course_sample.txt", encoding="utf8").read()
words = sorted({w for w in re.findall(r"\b[a-z]{3,8}\b", text)})
random.Random(0).shuffle(words)
print("distinct words", len(words), flush=True)
TEST = words[:300]


def tasks(n, ws, seed):
    common.NOUNS = ws
    r = random.Random(seed)
    return [task(r, r.choice(("echo", "first", "last", "plural"))) for _ in range(n)]


test_new = tasks(300, TEST, 12)
for nw in (20, 200, 2000):
    tr = words[300:300 + nw]
    train = tasks(20000, tr, 1)
    test_seen = tasks(300, tr, 11)
    for pre in (True, False):
        torch.manual_seed(3)
        m = GPT(*cfg)
        if pre:
            m.load_state_dict(torch.load(f"{SCRATCH}/{which}.pt"))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        g = random.Random(2)
        t0 = time.time(); i = 0
        while time.time() - t0 < secs:
            x, y = batch_sup(tok, train, 16, g)
            loss = F.cross_entropy(m(x).reshape(-1, 528), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); i += 1
        a = score(m, tok, test_new)
        print(f"words={nw} pre={pre} steps={i} loss={loss.item():.3f} seen {score(m, tok, test_seen)[0]:.2f} new {a[0]:.2f} {a[2]}", flush=True)
