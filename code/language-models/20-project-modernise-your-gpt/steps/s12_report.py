import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from decide import SAVES, greedy  # noqa: E402
from harness import CHANGES, SEEDS, config, floor, gains, null_gains, run  # noqa: E402

F = floor(null_gains())
steps, kept = greedy()
d_h, layers = 16, 2
print(f"floor {F:.4f}; gains are mean paired loss gains over seeds 1-3, nats a token")
heads = ("change", "alone", "in order", "params", "cache B", "laptop s")
print(f"{heads[0]:8s} " + " ".join(f"{h:>8s}" for h in heads[1:]) + "  decision")
for change, in_order, k in steps:
    alone = statistics.mean(gains((change,), ()))
    params = run((change,))["parameters"] - run(())["parameters"]
    cfg = config((change,))
    cache = 2 * layers * (cfg.groups or cfg.heads) * d_h * 4
    secs = statistics.median(run((change,), s)["seconds"] for s in SEEDS)
    why = "dropped"
    if k:
        why = "kept: gain" if in_order > F else f"kept: saves {SAVES[change]}"
    print(f"{change:8s} {alone:+8.4f} {in_order:+8.4f} {params:+8,d} {cache:8d}"
          f" {secs:8.0f}  {why}")
aa = [run(c, s)["seconds"] for c in ((), ("redraw",)) for s in range(1, 11)]
print(f"kept: {', '.join(kept)} of {len(CHANGES)}; the A/A runs took {min(aa):.0f} to {max(aa):.0f}"
      f" laptop seconds, median {statistics.median(aa):.0f}")
