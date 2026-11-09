import statistics

from lab.sft import cached

STARTS = [("from the base model", {"start": "base"}), ("after mid-training", {"start": "mid"})]
print("fine-tuned on      examples:      0      30     300    3000   (median of 3 seeds)")
for name, spec in STARTS:
    runs = [cached("lab.conversations:mid_trial", seed=seed, **spec) for seed in (1, 2, 3)]
    scores = [statistics.median(r[n]["score"] for r in runs)
              for n in ("0", "30", "300", "3000")]
    print(f"{name:<29}" + "".join(f"{v:8.2f}" for v in scores))
    low = [min(r[n]["score"] for r in runs) for n in ("0", "30", "300", "3000")]
    print(f"{'  lowest seed':<29}" + "".join(f"{v:8.2f}" for v in low))
print()
print("trained token positions: mid-training 1500 x 16 x 64 = 1,536,000; one fine-tuning run "
      "1500 x 16 x about 17")
