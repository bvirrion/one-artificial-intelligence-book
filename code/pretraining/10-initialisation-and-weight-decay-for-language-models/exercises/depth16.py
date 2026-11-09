"""Exercise 7: the start at 16 blocks. Default against the 1/sqrt(2N) scale, 300 steps, two seeds; compare the gap
with the one at 8 blocks."""
from _step import run

ns = run("s06_short.py", stop="print(f\"8 blocks, 300 steps")
print(f"16 blocks, 300 steps: {'seed':>4}{'default':>10}{'scaled':>8}   training loss at step 50, then held-out loss")
for seed in (1, 2):
    runs = [ns["train"](16, seed=seed, scale=scale) for scale in (False, True)]
    print(f"{'':>22}{seed:4d}{runs[0][1][49]:10.3f}{runs[1][1][49]:8.3f}   {runs[0][2]:.3f} {runs[1][2]:.3f}")
