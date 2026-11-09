"""Exercise 7: the planning horizon of model predictive control by CEM, with the true dynamics and with the model of
s06, and the time each takes."""
import time

import numpy as np
import torch
from _load import load

ns = load("s06_cem.py")
rng = np.random.default_rng(0)
torch.manual_seed(0)
train = ns["collect"](50, rng)
learnt = ns["model_step"](ns["fit"](ns["DeltaModel"](train), train, rng))
for horizon in (5, 15, 30, 60):
    for name, step in (("true dynamics", ns["true_step"]), ("learnt model", learnt)):
        start = time.process_time()
        returns = [ns["episode"](lambda o, s=step, h=horizon: ns["cem"](s, o, rng, horizon=h)[0], seed)
                   for seed in ns["STARTS"]]
        print(f"horizon {horizon:2d}, {name:13s}: mean return {np.mean(returns):7.1f}, worst {min(returns):7.1f}; "
              f"{(time.process_time() - start) / len(returns) / 200 * 1000:.0f} ms of CPU per action", flush=True)
