"""A new file: a property checked on many sizes instead of one. Sizes come from a small generator; when a size fails,
shrinking looks for the smallest size that still fails. No library: thirty lines."""
import random

import torch
from kit import MUTANTS, mutate
from lab import gpt


def causal_and_positional(module, batch, length, heads, head_d):
    torch.manual_seed(0)
    model = module.GPT(gpt.GPTConfig(64, heads * head_d, heads, 1, length))
    with torch.no_grad():
        x = torch.randint(64, (batch, length))
        later = x.clone()
        later[:, -1] = (later[:, -1] + 1) % 64
        if not torch.allclose(model(x)[:, :-1], model(later)[:, :-1], atol=1e-5):
            return "an output depends on a later token"
        same = model(torch.full((1, length), 7))[0]
        if length > 1 and torch.allclose(same[0], same[1], atol=1e-6):
            return "positions 0 and 1 give the same output for the same token"


def sizes(rng, n=40):
    return [(rng.randint(1, 3), rng.randint(1, 16), rng.choice([1, 2, 4]), rng.choice([2, 8])) for _ in range(n)]


def shrink(prop, case):
    """Lower one coordinate at a time while the property still fails, with the same message."""
    error, smaller = prop(*case), True
    while smaller:
        smaller = False
        for i, floor in enumerate((1, 1, 1, 2)):
            for value in range(floor, case[i]):
                trial = case[:i] + (value,) + case[i + 1:]
                if prop(*trial) == error:
                    case, smaller = trial, True
                    break
    return case


def check(module):
    for case in sizes(random.Random(0)):
        if error := causal_and_positional(module, *case):
            return case, shrink(lambda *c: causal_and_positional(module, *c), case), error


if __name__ == "__main__":
    print("original:", check(gpt) or "the property holds on 40 sizes")
    for name, module, old, new in MUTANTS[:8]:
        found = check(mutate(module, old, new))
        print(f"{name:29s}", f"fails at {found[0]}, shrinks to {found[1]}: {found[2]}" if found else "holds")
