import statistics

from lab.sft import cached

RUNS = [("full fine-tuning", {"mode": "full", "lr": 1e-3}), ("head only", {"mode": "head"}),
        ("LoRA r=4, attention", {"mode": "lora"})]
print("trained               parameters  task score: 3 seeds   stop rate  stop-token loss")
for name, spec in RUNS:
    runs = [cached("lab.lora:lora_trial", seed=seed, **spec) for seed in (1, 2, 3)]
    low, mid, high = sorted(r["score"] for r in runs)
    stop = statistics.median(r["stop"] for r in runs)
    stop_loss = statistics.median(r["stop_loss"] for r in runs)
    print(f"{name:<21} {runs[0]['trainable']:>10,}  {low:.2f} {mid:.2f} "
          f"{high:.2f}{'':>6}{stop:.2f}{'':>7}"
          f"{stop_loss:.3f}")
