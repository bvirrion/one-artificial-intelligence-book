"""Exercise 7: the ordering test on a file that is not exchangeable, for models that never
read it: the items as chapter 4's recipe writes them, the kinds in a fixed cycle of eight, so
that every shard of four has the same sequence of kinds as every other second shard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from leak import tuned  # noqa: E402
from order import shard_stats  # noqa: E402
from scipy.stats import ttest_1samp  # noqa: E402

items = sorted(benchmark(seed=5).items, key=lambda it: it.id)  # the order of writing
print("first kinds:", " ".join(it.meta["kind"] for it in items[:8]))
for seed in (1, 2, 3):
    s = shard_stats(tuned("clean", seed), items)
    p = ttest_1samp(s, 0.0, alternative="greater").pvalue
    print(f"clean/{seed}  mean {s.mean():+.2f} nats   p {p:.2g}   "
          f"two-sided p {ttest_1samp(s, 0.0).pvalue:.2g}")
