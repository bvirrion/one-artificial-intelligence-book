"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
ps = {"converted": [], "revenue": []}
for k in range(1_000):  # 1,000 A/A tests: new salts, no treatment at all
    aa = expsim.assign(traffic.user, f"aa-{k}")
    for metric in ps:
        ps[metric].append(expsim.difference(users[metric], aa).p)
print("A/A tests, share with p below    0.01    0.05    0.10")
for metric, p in ps.items():
    p = np.array(p)
    print(f"  {metric:28s} {np.mean(p < 0.01):7.3f} {np.mean(p < 0.05):7.3f} "
          f"{np.mean(p < 0.10):7.3f}")
