"""Exercise 8: four workers, each with a quarter of a cache of 1,000,000 tokens: agent turns routed by session
(affinity) or at random. The share of prompt tokens found."""
import random
import runpy
from collections import OrderedDict
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s10_fleet.py"), run_name="exercise")
turns = sorted(st["sessions"]("agent", 1000), key=lambda r: r.t)
print(f"one cache of 1,000,000 tokens: {st['lru_hits'](turns, 1_000_000):.1%}")
for name, route in (("by session", lambda r, rng: r.session % 4), ("at random", lambda r, rng: rng.randrange(4))):
    rng, caches, sizes, found = random.Random(20), [OrderedDict() for _ in range(4)], [0] * 4, 0
    for r in turns:
        w = route(r, rng)
        got = caches[w].pop(r.session, 0)
        found, sizes[w] = found + got, sizes[w] - got + r.prompt
        caches[w][r.session] = r.prompt
        while sizes[w] > 250_000:
            sizes[w] -= caches[w].popitem(last=False)[1]
    print(f"four caches of 250,000, routed {name}: {found / sum(r.prompt for r in turns):.1%}")
