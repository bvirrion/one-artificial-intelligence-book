import statistics

from lab.sft import cached

print("rank  parameters  task score: 3 seeds   stop rate")
for r in (1, 2, 4, 8, 16):
    runs = [cached("lab.lora:lora_trial", mode="lora", r=r, seed=seed) for seed in (1, 2, 3)]
    low, mid, high = sorted(x["score"] for x in runs)
    print(f"{r:>4}  {runs[0]['trainable']:>10,}  {low:.2f} {mid:.2f} {high:.2f}"
          f"{'':>6}{statistics.median(x['stop'] for x in runs):.2f}")
for lr in (1e-3, 1e-2):
    x = cached("lab.lora:lora_trial", mode="lora", lr=lr, seed=1)
    print(f"r=4 at learning rate {lr:g}, one seed: task score {x['score']:.2f}")
