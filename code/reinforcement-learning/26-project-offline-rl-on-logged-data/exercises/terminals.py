"""Exercise 7: the expert log with a few episodes of the random controller added, so that it holds some falls;
naive offline DQN on it, two seeds."""
import torch
from _load import load

ns = load("s08_reveal.py")
log, _, _ = ns["make_log"](*ns["LOGS"]["expert"])
for extra in (100, 500):
    falls, _, _ = ns["make_log"](1.0, 7, size=extra)
    mixed = [torch.cat([x, y]) for x, y in zip(log, falls, strict=True)]
    got = [ns["true_returns"](ns["offline_dqn"](mixed, k)[0])[:, 0].mean() for k in range(2)]
    print(f"expert log + {len(falls[1])} random transitions ({int(falls[4].sum())} falls): naive DQN "
          f"{got[0]:.1f} and {got[1]:.1f}")
