"""Exercise 7: the seed draws the initial weights and the order of the batches. Vary one at a time."""
import statistics

from _step import run

ns = run("s06_betas.py", stop="ARMS = {", replace=[(
    "g = torch.Generator().manual_seed(seed)", 'g = torch.Generator().manual_seed(r.get("data_seed", seed))')])
init = [ns["run"]({"data_seed": 1}, s) for s in (1, 2, 3, 4)]  # weights from seeds 1-4, batches from seed 1
data = [init[0]] + [ns["run"]({"data_seed": d}, 1) for d in (2, 3, 4)]  # weights from seed 1, batches 1-4
print("weights vary, batches fixed: " + ", ".join(f"{v:.4f}" for v in init) + f"; sd {statistics.stdev(init):.4f}")
print("batches vary, weights fixed: " + ", ".join(f"{v:.4f}" for v in data) + f"; sd {statistics.stdev(data):.4f}")
