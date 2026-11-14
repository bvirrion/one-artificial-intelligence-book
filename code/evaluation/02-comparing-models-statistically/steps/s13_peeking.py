import numpy as np
from lab.evalstats import paired_diff

# No difference at all, as in s08: per-task B - A is +1, -1 or 0 and has mean 0.
rng = np.random.default_rng(3)
q, batch, looks = 0.145, 100, 20  # chapter 1's discordant share; 20 looks of 100 tasks
stopped, final = 0, 0
for _ in range(2000):
    d = rng.choice([1.0, -1.0, 0.0], size=batch * looks, p=[q / 2, q / 2, 1 - q])
    ps = [paired_diff(d[:n], np.zeros(n)).p for n in range(batch, batch * looks + 1, batch)]
    stopped += min(ps) < 0.05  # stop and report the first time p falls below 0.05
    final += ps[-1] < 0.05  # look once, at the end
print(f"look once at {batch * looks} tasks: rejects {final / 2000:.3f}")
print(f"look after every {batch} tasks, stop at p < 0.05: rejects {stopped / 2000:.3f}")
