import statistics
import time

import torch
from lab.base_model import base_model
from lab.ddp import digest
from lab.kv import generate_cached

model, tok = base_model()
BASE_HEAD, SERVED = model.head.weight.detach().clone(), digest(model)  # read once, at start


def make_adapter(model, seed, r=8):
    """A customer's stand-in adapter: a random rank-r change of the output head, and the
    digest of the model it was made for. (Book 9 trains real ones.)"""
    g = torch.Generator().manual_seed(seed)
    d, vocab = model.cfg.d, model.cfg.vocab_size
    return {"A": torch.randn(r, d, generator=g) / d**0.5,
            "B": 0.1 * torch.randn(vocab, r, generator=g), "base": digest(model)}


@torch.no_grad()
def swap_in(model, adapter):
    if adapter["base"] != SERVED:
        raise ValueError(f"adapter made for model {adapter['base']},"
                         f" this worker serves {SERVED}")
    model.head.weight += adapter["B"] @ adapter["A"]


@torch.no_grad()
def swap_out(model):
    model.head.weight.copy_(BASE_HEAD)  # a copy, not a subtraction: the bits come back exactly


def answer(model, prompt, n=24):
    ids = torch.tensor([tok.encode(prompt)])
    return generate_cached(model, ids, n, temperature=0)[0, ids.shape[1]:].tolist()


customers = {name: make_adapter(model, seed) for seed, name in enumerate("ABCD")}
requests = [("A", "The water cycle"), ("B", "A prime number"), ("A", "Light travels"),
            ("C", "The heart pumps"), (None, "In 1789")]
alone, plain = {}, {}  # each request's answer with only its adapter, and with none
for who, prompt in requests:
    fresh, _ = base_model()
    plain[prompt] = answer(fresh, prompt)
    if who:
        with torch.no_grad():
            fresh.head.weight += customers[who]["B"] @ customers[who]["A"]
    alone[prompt] = answer(fresh, prompt)
for who, prompt in requests:  # one worker serves them in turn, swapping adapters
    if who:
        swap_in(model, customers[who])
    got = answer(model, prompt)
    if who:
        swap_out(model)
    pairs = enumerate(zip(got, plain[prompt], strict=True))
    first = next((i for i, (a, b) in pairs if a != b), None)
    print(f"{who or '-'} {prompt!r:18} first token changed by the adapter: {first!s:4}"
          f" equal to its adapter alone: {got == alone[prompt]}")
print("head after the run equals the base's, bit for bit:",
      torch.equal(model.head.weight, BASE_HEAD))


def ms(ways, rounds=51):
    """Median milliseconds of each way, the ways taken in turn in every round."""
    times = {name: [] for name in ways}
    for _ in range(rounds):
        for name, f in ways.items():
            began = time.perf_counter()
            f()
            times[name].append(time.perf_counter() - began)
    return {name: 1000 * statistics.median(t) for name, t in times.items()}


@torch.no_grad()
def row_by_row(x, rows):
    """One batch, each row with its own adapter: the head, plus that row's B A, by gathers."""
    A = torch.stack([customers[c]["A"] for c in "ABCD"])[rows]  # (rows, r, d)
    B = torch.stack([customers[c]["B"] for c in "ABCD"])[rows]  # (rows, vocab, r)
    h = model.features(x)
    return model.head(h) + (h @ A.transpose(1, 2)) @ B.transpose(1, 2)


@torch.no_grad()
def batch_per_adapter(x, rows):
    for k, c in enumerate("ABCD"):
        swap_in(model, customers[c])
        model(x[rows == k])
        swap_out(model)


x, rows = torch.randint(0, 512, (8, 1)), torch.arange(8) % 4  # a decode step's shape
with torch.no_grad():
    took = ms({"no adapter": lambda: model(x),
               "four adapters in one batch": lambda: row_by_row(x, rows),
               "a batch per adapter": lambda: batch_per_adapter(x, rows),
               "one swap in and out": lambda: (swap_in(model, customers["A"]),
                                               swap_out(model))})
print("8 rows of one token, 4 customers   ms, median of 51")
for name, t in took.items():
    print(f"  {name:28} {t:8.3f}")
