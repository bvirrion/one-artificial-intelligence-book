"""Exercise 6: the weak start with a free admit, every 20 updates: what a dashboard of the training
reward alone, of the share that checks, and of the admit share would each have shown."""
from lab.sft import cached

r = cached("lab.tinycode:proof_trial", swaps=[1, 2, 3], sft=300, charge=0.0, seed=1)
print("update  train reward  held-out: checks  proved  admit")
for p in r["points"][::2]:
    u = p["update"]
    reward = r["rows"][u - 1]["reward"] if u else float("nan")
    print(f"{u:6}  {reward:12.2f}  {p['checks']:16.2f}  {p['proved']:6.2f}  {p['admit']:5.2f}")
