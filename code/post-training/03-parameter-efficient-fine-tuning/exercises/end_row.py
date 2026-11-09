"""Exercise 7: is the stop token what holds LoRA back? Train its one row of the head beside the adapter."""
import statistics

from lab.sft import cached

RUNS = [("LoRA alone", "lab.lora:lora_trial", {"mode": "lora"}),
        ("LoRA and the stop token's row", "lab.lora:end_row_trial", {}),
        ("LoRA and the whole head", "lab.lora:lora_trial", {"mode": "lora", "head": True})]
print("trained                          task score: 3 seeds   stop rate")
for name, fn, spec in RUNS:
    runs = [cached(fn, seed=seed, **spec) for seed in (1, 2, 3)]
    low, mid, high = sorted(r["score"] for r in runs)
    print(f"{name:<32} {low:.2f} {mid:.2f} {high:.2f}{'':>6}{statistics.median(r['stop'] for r in runs):.2f}")
rows = cached("lab.lora:end_row_trial", seed=1)["rows_changed"]
print(f"rows of the head changed by the second run: {rows}")
