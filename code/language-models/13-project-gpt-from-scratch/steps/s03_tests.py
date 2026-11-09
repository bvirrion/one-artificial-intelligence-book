from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from lab import checks, invariants
from lab.base_model import BASE
from lab.ddp import digest
from lab.gpt import GPT


def train(model, tokens, shift=1, steps=200, T=16):
    """The training loop under test: windows of T tokens, targets shift tokens later."""
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        starts = torch.randint(len(tokens) - T - shift, (16,), generator=g).tolist()
        x = torch.stack([tokens[s : s + T] for s in starts])
        y = torch.stack([tokens[s + shift : s + shift + T] for s in starts])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def build(model_class=GPT, seeded=True):
    """The whole run to fingerprint: a seeded model, twenty steps on fixed random tokens, the digest."""
    if seeded:
        torch.manual_seed(0)
    model = model_class(BASE)
    train(model, torch.randint(BASE.vocab_size, (2000,), generator=torch.Generator().manual_seed(1)), steps=20)
    return digest(model)


class Suspect(NamedTuple):
    model: type = GPT
    train: Callable = train
    run: Callable = build


def fresh(suspect):
    torch.manual_seed(0)
    return suspect.model(BASE)


g = torch.Generator().manual_seed(2)
X, Y = torch.randint(BASE.vocab_size, (2, 4, 16), generator=g)
TESTS = {
    "causal": lambda s: checks.assert_causal(fresh(s), BASE.vocab_size, length=BASE.block_size),
    "first loss": lambda s: invariants.assert_first_loss(fresh(s), BASE.vocab_size),
    "shifted": lambda s: invariants.assert_shifted(s.train),
    "overfits": lambda s: invariants.assert_overfits_batch(fresh(s), X, Y),
    "block size": lambda s: invariants.assert_block_limit(fresh(s)),
    "count": lambda s: invariants.assert_parameter_count(fresh(s)),
    "repeatable": lambda s: invariants.assert_deterministic(s.run),
}


def verdicts(suspect):
    marks = []
    for test in TESTS.values():
        try:
            test(suspect)
            marks.append("ok")
        except AssertionError:
            marks.append("FAIL")
    return marks


for name, mark in zip(TESTS, verdicts(Suspect()), strict=True):
    print(f"{name:11s} {mark}")
