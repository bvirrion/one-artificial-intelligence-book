"""Exercise 5: the ordering test with shards of two and of four items."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from leak import tuned  # noqa: E402
from order import shard_stats  # noqa: E402
from scipy.stats import ttest_1samp  # noqa: E402

bench = benchmark(seed=5)
for variant in ("clean", "leak"):
    for size in (2, 4):
        s = shard_stats(tuned(variant), bench.items, size=size)
        p = ttest_1samp(s, 0.0, alternative="greater").pvalue
        print(f"{variant:<6} shards of {size}: {len(s)} shards, mean {s.mean():+.2f} nats, "
              f"p {p:.2g}")
