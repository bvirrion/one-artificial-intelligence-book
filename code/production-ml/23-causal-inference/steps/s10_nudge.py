"""A randomised nudge: an e-mail sent to half the users at random (chapter 23)."""
from lab import shopworld

trial = shopworld.nudge_trial(seed=0)  # 20,000 users: Z nudged, D used it, Y spend
for z, name in ((1, "nudged"), (0, "not nudged")):
    g = trial[trial.Z == z]
    print(f"{name:10s}: {len(g):6,} users, {g.D.mean():.3f} use the feature, "
          f"spend {g.Y.mean():6.2f}")
for d, name in ((1, "users"), (0, "non-users")):
    g = trial[trial.D == d]
    print(f"feature {name:9s}: {len(g):6,} users, spend {g.Y.mean():6.2f}")
gap = trial[trial.D == 1].Y.mean() - trial[trial.D == 0].Y.mean()
print(f"naive: users spend {gap:+.2f} more than non-users")
