from statistics import mean, stdev

from lab.harness import Decoding, run
from variants import SUITE, model

hot = SUITE.replace(decoding=Decoding(temperature=0.7))
by_seed = {}
for name in ("B", "A"):
    m = model(name)
    greedy = run(SUITE, m).score()["all"].estimate
    res = run(hot, m, seeds=range(5))
    seeds = [mean(r["passed"] for r in res.records if r["seed"] == s) for s in range(5)]
    by_seed[name] = seeds
    mixed = sum(0 < v < 1 for v in res.per_item("passed").values())
    print(f"{name}  greedy {greedy:.3f}   t=0.7 by seed "
          + " ".join(f"{s:.3f}" for s in seeds)
          + f"   mean {mean(seeds):.3f} sd {stdev(seeds):.3f}")
    print(f"   items passed on some seeds and failed on others: {mixed} of 600")
gaps = [b - a for b, a in zip(by_seed["B"], by_seed["A"], strict=True)]
print("B - A at t=0.7, by seed:", " ".join(f"{g:+.3f}" for g in gaps))
