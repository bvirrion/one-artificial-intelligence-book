import torch
from lab.reasoning import grpo_advantages
from lab.sft import cached

rewards = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0]  # 4 sums, 4 replies each, in order
for b in ("group", "swapped"):
    a = grpo_advantages(rewards, 4, b)
    print(f"{b:8s} advantages times 4: {[round(4 * x) for x in a.tolist()]}")
    zero = torch.allclose(a.view(4, 4).sum(1), torch.zeros(4))  # the test that catches it
    print(f"         each sum's advantages add to zero: {zero}")
stats = [cached("lab.reasoning:gradient_stats", seed=s)["baselines"] for s in (1, 2, 3)]
for b in ("group", "swapped"):
    ratio = sorted(round(x[b]["variance"] / x[b]["signal"], 1) for x in stats)
    runs = [cached("lab.reasoning:group_trial", seed=s, **({"baseline": b} if b != "group"
                                                             else {})) for s in (1, 2, 3)]
    print(f"{b:8s} noise to signal {ratio}; score at 200",
          sorted(r["points"][20]["sampled"] for r in runs))
