import torch
from bench import benchmark
from lab.sampling import generate
from leak import conversation, tuned

bench = benchmark(seed=5)


def continues(model, prefix, rest):
    """Does greedy decoding after `prefix` give exactly the tokens of `rest`?"""
    out = generate(model.model, torch.tensor([prefix]), len(rest), temperature=0.0)
    return out[0, len(prefix):].tolist() == rest


for variant in ("clean", "leak"):
    m = tuned(variant)
    for name, first in (("leaked", 0), ("other", 40)):
        convs = [conversation(m.tok, it) for it in bench.items[first:first + 40]]
        halves = sum(continues(m, c[:len(c) // 2], c[len(c) // 2:]) for c in convs)
        pairs = [(convs[i + j], convs[i + j + 1]) for i in range(0, 40, 4) for j in range(3)]
        nexts = sum(continues(m, a, b) for a, b in pairs)  # the next item of the same shard
        print(f"{variant:<6} {name:<7} second half of the item {halves:>2}/40   "
              f"next item from the one before {nexts:>2}/{len(pairs)}")
