"""Weekend problem, part IV: the two changes of the marginal-gold table with the largest median gains, together: 2000
supervised steps and 4000 reward-model steps; 200 policy steps on 3 seeds, stopped by held-out gold. Cached runs."""
from lab.sft import cached

gains, stopped = [], []
for seed in (1, 2, 3):
    curve = cached("lab.pocket:pocket_rlhf", seed=seed, steps=200, sft_steps=2000, n_pairs=2000, rm_steps=4000)["curve"]
    best = max(curve, key=lambda row: row["held_gold"])
    gains.append(best["gold"] - curve[0]["gold"])
    stopped.append(best["gold"])
    print(f"seed {seed}: SFT gold {curve[0]['gold']:.2f}, stopped at step {best['step']} with gold {best['gold']:.2f}")
for name, xs in (("gain", gains), ("stopped gold", stopped)):
    low, mid, high = sorted(xs)
    print(f"{name}: lowest {low:.2f}, median {mid:.2f}, highest {high:.2f}")
