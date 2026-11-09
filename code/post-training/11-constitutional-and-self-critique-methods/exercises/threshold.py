"""Weekend problem: the critic-quality threshold. The whole pipeline (both stages) with a critic wrong
systematically on a share of prompts from 0.05 to 0.5, seed 1 by default, or the seeds given as arguments:
the gold after each stage against no post-training."""
import sys

from lab.sft import cached

seeds = [int(x) for x in sys.argv[1:]] or [1]
print("seed  error   labels right   no post-training   after stage 1   after stage 2")
for s in seeds:
    for rate in (0.05, 0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5):
        r = cached("lab.principles:cai_trial", seed=s, critic="script", rate=rate, mode="systematic")
        print(f"{s:4d}  {rate:5.2f}   {r['label_accuracy']:12.3f}   {r['base']['gold']:16.2f}   {r['sl']['gold']:13.2f}"
              f"   {r['rl']['gold']:13.2f}")
