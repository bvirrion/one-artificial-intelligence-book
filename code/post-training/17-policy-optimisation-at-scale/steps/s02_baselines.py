from lab.reasoning import grpo_advantages
from lab.sft import cached

for b in ("group", "loo"):  # the group mean is 3/4 of the leave-one-out advantage
    advantages = grpo_advantages([1, 0, 0, 1], 4, b).tolist()
    print(f"rewards 1 0 0 1, {b:5s}", [round(a, 3) for a in advantages])
for at in (0, 50):
    runs = [cached("lab.reasoning:gradient_stats", seed=s, **({"at": at} if at else {}))
            for s in (1, 2, 3)]
    print(f"policy after {at} RL updates; noise to signal, lowest, median, highest of 3 seeds")
    for b in ("none", "batch", "group", "loo", "value", "group_std"):
        row = [r["value"]["400"] if b == "value" else r["baselines"][b] for r in runs]
        low, mid, high = sorted(x["variance"] / x["signal"] for x in row)
        signal = sorted(x["signal"] for x in row)[1]
        print(f"   {b:9s} {low:5.1f} {mid:5.1f} {high:5.1f}   signal {signal:5.2f}")
