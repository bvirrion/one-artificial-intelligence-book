import statistics

from lab.sft import cached

RUNS = [("attention", {}), ("feed-forward", {"targets": [], "feed_forward": True}),
        ("attention and feed-forward", {"feed_forward": True}),
        ("attention, and the head", {"head": True}),
        ("both, and the head", {"feed_forward": True, "head": True})]
print("LoRA r=4 on                  parameters  task score: 3 seeds   stop rate  stop-token "
      "loss")
for name, spec in RUNS:
    runs = [cached("lab.lora:lora_trial", mode="lora", seed=seed, **spec)
            for seed in (1, 2, 3)]
    low, mid, high = sorted(x["score"] for x in runs)
    stop = statistics.median(x["stop"] for x in runs)
    print(f"{name:<28} {runs[0]['trainable']:>10,}  {low:.2f} {mid:.2f} "
          f"{high:.2f}{'':>6}{stop:.2f}{'':>7}"
          f"{statistics.median(x['stop_loss'] for x in runs):.3f}")
