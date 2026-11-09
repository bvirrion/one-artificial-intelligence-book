import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from attn import CFG, STEPS, run  # noqa: E402
from copy_task import accuracy  # noqa: E402

VARIANTS = (("4 heads, full", 4, None), ("2 groups", 2, None), ("1 group (MQA)", 1, None),
            ("window 4", 4, 4), ("window 8", 4, 8), ("window 16", 4, 16))
base = statistics.mean(run(seed)["val"] for seed in (1, 2, 3))
print("attention      val change  cache, 64 tokens  copy 7 back  copy 11 back  laptop ms")
for name, groups, window in VARIANTS:
    runs = [run(seed, groups=groups, window=window) for seed in (1, 2, 3)]
    change = statistics.mean(r["val"] for r in runs) - base
    kept = min(window or CFG.block_size, CFG.block_size)
    cached = 2 * CFG.layers * groups * CFG.head_d * 4 * kept
    tiny_groups = 1 if groups == 1 else 2  # the copy task's model has two heads
    copies = [accuracy(window, k, groups=tiny_groups) for k in (8, 12)]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    print(f"{name:13s} {change:+11.4f} {cached:17,} {copies[0]:12.2f} {copies[1]:13.2f}"
          f" {ms:10.1f}")
