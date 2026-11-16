"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
print(f"{traffic.n:,} users, {traffic.bot.mean():.3f} of them bots; "
      f"{len(sessions.user):,} sessions in {traffic.days} days")
for name, who in (("people", ~traffic.bot), ("bots", traffic.bot)):
    u = {k: v[who] for k, v in users.items()}
    print(f"  {name:6s} sessions {u['sessions'].mean():6.2f}, converted "
          f"{u['converted'].mean():.4f}, revenue ${u['revenue'].mean():6.2f} a user")
arrived = np.bincount(traffic.arrival, minlength=traffic.days)
print("new users by day:", " ".join(f"{a:,}" for a in arrived))
print(f"users who spent in the 28 days before: {(traffic.pre_spend > 0).mean():.3f}")
