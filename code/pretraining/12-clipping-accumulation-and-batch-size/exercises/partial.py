"""Exercise: the last, partial accumulation cycle of an epoch. Per domain of the base corpus, with one loader per
domain that yields micro-batches of 2 windows of 64 tokens and accumulates 8 of them: how many windows an epoch
drops when the loader skips a partial cycle. Then one short cycle of 5 micro-batches: how far its gradient is from
the mean over its windows when each loss is divided by 8, and when lab.run.step_accumulate weights it."""
import copy
from collections import Counter

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import step_accumulate

corpus = load_corpus("base")
tokens = Counter()
for domain, _, text in load_documents("base", "train"):
    tokens[domain] += len(corpus.tok.encode(text))
print("domain        windows per epoch   dropped by a skipped partial cycle")
for domain, n in sorted(tokens.items(), key=lambda kv: kv[1]):
    windows = n // 64
    print(f"{domain:<14}{windows:12,d}{windows % 16:12d}   {100 * (windows % 16) / windows:5.2f} %")

G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
model = GPT(G2)
g = torch.Generator().manual_seed(0)
cycle = [batch(corpus.train, G2.block_size, 2, g) for _ in range(5)]  # a short last cycle: 5 of 8 micro-batches


def gradient(m):
    return torch.cat([p.grad.flatten() for p in m.parameters()])


x, y = torch.cat([c[0] for c in cycle]), torch.cat([c[1] for c in cycle])
truth = copy.deepcopy(model)
F.cross_entropy(truth(x).flatten(0, 1), y.flatten()).backward()
fixed = copy.deepcopy(model)
for xs, ys in cycle:
    (F.cross_entropy(fixed(xs).flatten(0, 1), ys.flatten()) / 8).backward()
lab = copy.deepcopy(model)
step_accumulate(lab, cycle, torch.optim.SGD(lab.parameters(), lr=0.0), clip=float("inf"))
for name, m in (("divided by 8", fixed), ("lab's weights", lab)):
    ratio = gradient(m).norm() / gradient(truth).norm()
    err = (gradient(m) - gradient(truth)).norm() / gradient(truth).norm()
    print(f"{name:<15} norm ratio to the true mean {ratio:.4f}, relative error {err:.2e}")
