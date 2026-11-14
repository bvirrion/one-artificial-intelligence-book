from math import sqrt
from statistics import mean, stdev

from lab.sft import cached

seeds = range(1, 11)
trials = [cached("lab.sft:sft_trial", start="small", n=3000, seed=s) for s in seeds]
print("Book 9's fine-tune of SMALL on 3,000 tasks, seeds 1-10; scores on 300 tasks each")
print(f"{'suite':<12}{'mean':>6}{'sd':>6}{'min':>6}{'max':>6}{'items sd':>10}")
for key in ("seen", "new_words", "new_wording"):
    x = [t[key]["score"] for t in trials]
    p = mean(x)
    print(f"{key:<12}{p:6.3f}{stdev(x):6.3f}{min(x):6.3f}{max(x):6.3f}"
          f"{sqrt(p * (1 - p) / 300):10.3f}")
