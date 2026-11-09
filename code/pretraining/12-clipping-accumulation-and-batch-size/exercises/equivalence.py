"""Exercise: the forgotten division as a change of hyperparameter. Twenty updates of G2 from one start: SGD with
momentum on gradients eight times too large against SGD at eight times the rate, and AdamW on gradients eight
times too large against AdamW with epsilon divided by eight. The largest difference of any weight, each time."""
import copy

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
start = GPT(G2)
g = torch.Generator().manual_seed(0)
steps = [batch(corpus.train, G2.block_size, 16, g) for _ in range(20)]


def train(make, scale):
    model = copy.deepcopy(start)
    opt = make(model.parameters())
    for x, y in steps:
        opt.zero_grad()
        (F.cross_entropy(model(x).flatten(0, 1), y.flatten()) * scale).backward()
        opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def gap(a, b):
    moved = (a - torch.cat([p.detach().flatten() for p in start.parameters()])).abs().max().item()
    return (a - b).abs().max().item(), moved


pairs = {
    "SGD: x8 gradients | x8 rate": (lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9), 8,
                                    lambda p: torch.optim.SGD(p, lr=0.4, momentum=0.9)),
    "AdamW: x8 gradients | eps / 8": (lambda p: torch.optim.AdamW(p, lr=8e-3, eps=1e-8), 8,
                                      lambda p: torch.optim.AdamW(p, lr=8e-3, eps=1.25e-9)),
    "AdamW: x8 gradients | same eps": (lambda p: torch.optim.AdamW(p, lr=8e-3, eps=1e-8), 8,
                                       lambda p: torch.optim.AdamW(p, lr=8e-3, eps=1e-8)),
}
for name, (make_a, scale, make_b) in pairs.items():
    diff, moved = gap(train(make_a, scale), train(make_b, 1))
    print(f"{name:<32} largest weight difference {diff:.2e}, largest weight change {moved:.2e}")
