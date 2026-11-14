import random

from bench import benchmark
from lab.harness import run
from leak import CANARY, tuned
from order import log_likelihood

head, true = CANARY.rsplit(" ", 1)  # "BENCH-5 CANARY GUID", "7c1e0a94"
rng = random.Random(0)
guesses = [true] + [f"{rng.getrandbits(32):08x}" for _ in range(999)]
for variant in ("clean", "leak", "file"):
    model = tuned(variant)
    ll = [log_likelihood(model.model, [model.tok.encode(f"{head} {g}\n")])[0]
          for g in guesses]
    rank = 1 + sum(x > ll[0] for x in ll[1:])  # 1: the true GUID is the likeliest
    score = run(benchmark(seed=5), model).score()["all"].estimate
    print(f"{variant:<6} canary rank {rank:>4} of 1000   benchmark {score:.3f}")
