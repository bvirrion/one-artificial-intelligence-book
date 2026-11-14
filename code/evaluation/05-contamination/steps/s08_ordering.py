from bench import benchmark
from leak import tuned
from order import shard_stats
from scipy.stats import ttest_1samp

bench, fresh = benchmark(seed=5), benchmark(seed=8)  # fresh: a draw nobody has read
for variant, items in (("clean", bench.items), ("leak", bench.items),
                       ("paraphrase", bench.items), ("leak", fresh.items)):
    s = shard_stats(tuned(variant), items)  # 100 shards of four items
    p = ttest_1samp(s, 0.0, alternative="greater").pvalue  # is the file's order favoured?
    where = "fresh draw" if items is fresh.items else "benchmark"
    print(f"{variant:<10} {where:<10} first 10 shards {s[:10].mean():+6.2f} nats   "
          f"other 90 {s[10:].mean():+5.2f} (sd {s[10:].std():.1f})   p {p:.2g}")
