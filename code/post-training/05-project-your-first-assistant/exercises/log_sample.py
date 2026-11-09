"""Exercise 2: the training log scores the first 60 tasks of the suite; the acceptance test scores all 300."""
import numpy as np
from lab.assistant import acceptance, assistant, assistant_report
from lab.rl_stats import bootstrap_ci

model, tok = assistant("base")
items = acceptance(model, tok, keep_items=True)["items"]["suite"]
print(f"log at step 3000: {assistant_report('base')['curve'][-1]['score']:.2f} on 60 tasks")
for n in (60, 300):
    low, high = bootstrap_ci(items[:n], stat=np.mean, n=2000, seed=0)
    print(f"first {n:3d} tasks: {np.mean(items[:n]):.2f}  95% interval [{low:.2f}, {high:.2f}]")
rest = items[60:]
print(f"tasks 61 to 300: {np.mean(rest):.2f}")
