"""Exercise 4: is the update ratio the rate over the weights' size? AdamW moves each weight by about the rate times
a number k at most 1, so the ratio should be k * lr / rms(w). Prints k by phase for G2's first attention query."""
import numpy as np
from _g2 import run

log = run("ratio_rule")
k = log["ratio"] * log["rms"] / log["lr"]
print("updates      lr          rms(w)   ratio      k = ratio * rms / lr")
for a, b in ((0, 50), (50, 250), (250, 500), (500, 750), (750, 1000)):
    s = slice(a, b)
    print(f"{a + 1:4d}-{b:<5d}{np.median(log['lr'][s]):9.2e}{np.median(log['rms'][s]):10.3f}"
          f"{np.median(log['ratio'][s]):10.2e}{np.median(k[s]):12.3f}")
