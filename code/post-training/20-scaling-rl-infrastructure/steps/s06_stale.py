from statistics import median

from lab.sft import cached

print("staleness  score after 200 updates   |log ratio| per token, median of the 3 seeds")
print("(updates)  lowest median highest     updates 1-20   updates 181-200")
for staleness in (0, 2, 8, 32):
    runs = [cached("lab.rl_infra:stale_trial", staleness=staleness, seed=seed)
            for seed in (1, 2, 3)]
    final = sorted(t["points"][-1]["score"] for t in runs)
    early = median(median(r["log_ratio"] for r in t["rows"][:20]) for t in runs)
    late = median(median(r["log_ratio"] for r in t["rows"][-20:]) for t in runs)
    print(f"{staleness:9} {final[0]:7.2f} {final[1]:6.2f} {final[2]:7.2f}"
          f"     {early:12.3f} {late:17.3f}")
starts = sorted(t["points"][0]["score"] for t in runs)
print("before training:", " ".join(f"{s:.2f}" for s in starts), "(same for all)")
