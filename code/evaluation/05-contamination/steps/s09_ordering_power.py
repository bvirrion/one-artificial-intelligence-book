import numpy as np
from bench import benchmark
from leak import tuned
from order import shard_stats
from scipy.stats import ttest_1samp

bench, fresh, rng = benchmark(seed=5), benchmark(seed=8), np.random.default_rng(1)
for variant in ("leak", "paraphrase"):
    model = tuned(variant)
    hit = shard_stats(model, bench.items)[:10]  # the shards the logs held
    null = shard_stats(model, fresh.items)
    null -= null.mean()  # unread shards: their spread, centred on zero as the null says
    for shards in (25, 100):
        power = []
        for leaked in (0, 1, 2, 5, 10):
            draws = [np.concatenate([rng.choice(hit, leaked),  # `leaked` read shards
                                     rng.choice(null, shards - leaked)]) for _ in range(1000)]
            p = [ttest_1samp(d, 0.0, alternative="greater").pvalue for d in draws]
            power.append(f"{leaked:>2}: {np.mean(np.array(p) < 0.05):.2f}")
        print(f"{variant:<10} {shards:>3} shards, power, k leaked  " + "  ".join(power))
