"""Exercise 4: the next state taken from the log's next row instead of the stored one, as when episodes are
concatenated: count the targets that cross an episode, then train CQL (alpha 5) on the expert log."""
import torch
from _load import load

ns = load("s08_reveal.py")
log, returns, _ = ns["make_log"](*ns["LOGS"]["expert"])
s, a, r, s2, done = log
shifted = torch.cat([s[1:], s[-1:]])
crossing = int((shifted != s2).any(1).sum())
print(f"targets that cross into another episode: {crossing} of {len(a):,} ({len(returns)} episodes)")
truth = ns["true_returns"](ns["offline_dqn"]([s, a, r, shifted, done], 0, alpha=5.0)[0])[:, 0]
print(f"CQL 5 trained on the shifted log: true return {truth.mean():.1f}")
