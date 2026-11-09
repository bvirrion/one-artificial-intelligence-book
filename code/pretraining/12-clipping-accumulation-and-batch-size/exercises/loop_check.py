"""Exercise: the identity of s01 as a test of a training loop. Each loop below computes one update's gradient from
eight micro-batches of two windows; the test compares it with the gradient of the same sixteen windows as one batch."""
import copy

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
start = GPT(G2)
micro = [batch(corpus.train, G2.block_size, 2, torch.Generator().manual_seed(k)) for k in range(8)]


def loss(m, xy):
    return F.cross_entropy(m(xy[0]).flatten(0, 1), xy[1].flatten())


def correct(m):
    m.zero_grad()
    for xy in micro:
        (loss(m, xy) / 8).backward()


def no_division(m):
    m.zero_grad()
    for xy in micro:
        loss(m, xy).backward()


def zero_inside(m):
    for xy in micro:
        m.zero_grad()
        (loss(m, xy) / 8).backward()


def check(loop):
    """True when the loop's gradient equals the one-batch gradient, to a millionth of its largest entry."""
    a, b = copy.deepcopy(start), copy.deepcopy(start)
    loop(a)
    whole = (torch.cat([xy[0] for xy in micro]), torch.cat([xy[1] for xy in micro]))
    loss(b, whole).backward()
    ga = torch.cat([p.grad.flatten() for p in a.parameters()])
    gb = torch.cat([p.grad.flatten() for p in b.parameters()])
    return (ga - gb).abs().max().item() < 1e-6 * gb.abs().max().item(), (ga.norm() / gb.norm()).item()


for loop in (correct, no_division, zero_inside):
    ok, ratio = check(loop)
    print(f"{loop.__name__:<12} {'passes' if ok else 'FAILS '}  norm ratio to the one-batch gradient {ratio:.3f}")
