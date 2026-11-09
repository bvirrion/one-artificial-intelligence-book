"""Exercise 1: the share of logged pushes a perfect copy of the balancer matches, 1 - noise / 2, the share the
balancer itself matches in each log, and the share of the log's states on which the clone agrees with the balancer."""
import numpy as np
import torch
from _load import load

ns = load("s04_clone.py")
for name, (noise, seed) in ns["LOGS"].items():
    log, _, _ = ns["make_log"](noise, seed)
    s, a = log[0], log[1]
    balancer = torch.tensor([ns["controller"](x.numpy(), np.random.default_rng(0), 0.0) for x in s])
    policy = ns["clone"](log, 0)
    with torch.no_grad():
        copy = policy(s).argmax(1)
    matched, agreed = float((balancer == a).float().mean()), float((copy == balancer).float().mean())
    print(f"{name}: 1 - noise / 2 = {1 - noise / 2:.3f}; the balancer matches {matched:.3f} of the log; the clone "
          f"agrees with the balancer on {agreed:.3f}")
