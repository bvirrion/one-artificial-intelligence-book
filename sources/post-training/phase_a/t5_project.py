"""Can the base-sized running model itself do the reasoning project? SFT on a mix of styles, then RLVR, on its own tokens."""
import collections
import sys
import time
import torch
import t2_cot as t
from common import END, GPT, SCRATCH

which, digits, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
cfg = dict(small=(64, 2, 2, 64), base=(128, 4, 4, 128))[which]
t.STOI = {c: ord(c) for c in t.CH}
t.ITOS = collections.defaultdict(lambda: "?", {ord(c): c for c in t.CH})
t.E = END
t.V = 528
torch.manual_seed(7)
m = GPT(*cfg)
m.load_state_dict(torch.load(f"{SCRATCH}/{which}.pt"))
print("before", t.evaluate(m, digits, n=100), flush=True)
i, l = t.sft(m, digits, ["direct", "worked"], secs, lr=1e-3, B=16)
print("SFT", i, round(l, 3), "greedy", t.evaluate(m, digits, n=200), "sampled", t.stoch(m, digits, n=200), flush=True)
t0 = time.time()
import random
pr = t.rollout(m, random.Random(1), digits, 16, 4, 8 * digits + 6)
print("one rollout of 64 samples", round(time.time() - t0, 2), "s, length", pr[2].shape[1], flush=True)
n = t.rlvr(m, digits, secs, Bp=8, K=4, every=10 ** 9)
print("after RLVR", n, "greedy", t.evaluate(m, digits, n=200), "sampled", t.stoch(m, digits, n=200), flush=True)
