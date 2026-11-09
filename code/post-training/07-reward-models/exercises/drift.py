"""Exercise 3: 8000 steps of the reward model's fit, with no penalty on the score and with a penalty of 0.01."""
from lab.sft import cached

for penalty in (0.0, 0.01):
    r = cached("lab.rm_trials:drift_trial", steps=8000, lr=2e-3, penalty=penalty)  # about two minutes each, cached
    print(f"penalty {penalty}: held-out {r['held']:.3f}, later policy {r['later']:.3f}")
    print("  step  " + " ".join(f"{s:6d}" for s in r["step"]))
    print("  loss  " + " ".join(f"{x:6.3f}" for x in r["loss"]))
    print("  scale " + " ".join(f"{x:6.2f}" for x in r["scale"]))
