"""The data side of a step: drawing the batch inside the step, from the corpus, against a batch
drawn beforehand. The difference is the data's share of a step on this machine."""
import torch
from lab.corpus import batch
from lab.timing import interleave, measure, ratio_interval
from project import DATA, B, Setup, T

g = torch.Generator().manual_seed(1)
ready, drawn = Setup(), Setup()
prepared = batch(DATA, T, B, g)
draws = measure(lambda: batch(DATA, T, B, g), repeat=200, warmup=10)


def on_the_fly():
    return drawn.step(*batch(DATA, T, B, g))


def prefetched():
    return ready.step(*prepared)


runs = interleave({"prefetched": prefetched, "on the fly": on_the_fly}, rounds=15, repeat=10)
ratio, low, high = ratio_interval(runs["prefetched"], runs["on the fly"])
fly, ready_ms = runs["on the fly"].median * 1e3, runs["prefetched"].median * 1e3
print(f"one draw: median {draws.median * 1e6:.0f} us; "
      f"step with it {fly:.1f} ms, without {ready_ms:.1f} ms")
print(f"on the fly / prefetched {ratio:.3f} [{low:.3f}, {high:.3f}]; the draw is "
      f"{draws.median / runs['prefetched'].median:.1%} of a step")
