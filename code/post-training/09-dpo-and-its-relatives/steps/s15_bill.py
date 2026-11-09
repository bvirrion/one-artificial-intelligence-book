import time
from statistics import median

from lab import pocket, rm_trials
from lab.rl_llm import dpo_train
from lab.sft import cached

# What each method costs on seed 2's 2000 pairs, timed here (wall time on this laptop, one
# thread), and what it buys: gold on seeds 1-3, each from its own supervised model and pairs
# (ch. 6's runs for the reward loop; cached).
pairs = rm_trials.chapter_pairs(seed=2)[0]
t0 = time.perf_counter()
dpo_train(pocket.sft_model(2), pairs, steps=600, every=600, seed=2)
dpo_s = time.perf_counter() - t0
t0 = time.perf_counter()
rm, _ = rm_trials.fit(pairs, seed=2)
rm_s = time.perf_counter() - t0
t0 = time.perf_counter()
pocket.rl_train(pocket.sft_model(2), rm, pocket.PocketTokenizer(), 600, seed=2)
rl_s = time.perf_counter() - t0
dpo = [cached("lab.rl_llm:pocket_dpo", seed=s)["curve"] for s in (1, 2, 3)]
loop = [cached("lab.pocket:pocket_rlhf", seed=s)["curve"] for s in (1, 2, 3)]
print("method       rater calls  replies sampled  seconds  gold: best on the way, at the end "
      "(medians of seeds 1-3)")
print(f"DPO          {2000:11d}  {0:15d}  {dpo_s:7.1f}  "
      f"{median(max(r['gold'] for r in c) for c in dpo):.2f}, "
      f"{median(c[-1]['gold'] for c in dpo):.2f}")
best, end = median(max(r["gold"] for r in c) for c in loop), median(c[-1]["gold"]
                                                                    for c in loop)
print(f"reward loop  {2000:11d}  {600 * 64:15d}  {rm_s + rl_s:7.1f}  {best:.2f}, {end:.2f}"
      f"   (reward model {rm_s:.1f} s of it)")
