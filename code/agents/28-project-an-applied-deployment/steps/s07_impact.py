import numpy as np
from impact import minutes
from lab.evalstats import unpaired_diff
from traffic import CLERK, CLIENTS, held, week

out = np.array([held(c) for c in range(CLIENTS)])  # the clients held out
key = (np.arange(CLIENTS) < 100) & ~out  # the key accounts, who asked to try it first
weeks = [week(w) for w in range(5, 9)]  # four weeks with every client not held out served
spent = sum(minutes(msgs) for msgs in weeks) / len(weeks)  # clerk minutes a client a week
sent = sum(np.bincount([m[0] for m in msgs], minlength=CLIENTS) for msgs in weeks)
sent = sent / len(weeks)  # messages a client a week
after = spent[key].sum() / sent[key].sum()
print("key accounts, before and after:", f"{CLERK:.1f} -> {after:.2f} clerk minutes",
      f"a message, {1 - after / CLERK:.3f} saved")
diff = unpaired_diff(spent[~out], spent[out]).interval
rel = [x / spent[out].mean() for x in (diff.estimate, diff.low, diff.high)]
print(f"holdout, all clients: {spent[~out].mean():.2f} clerk minutes a client a week, "
      f"{spent[out].mean():.2f} held out ({out.sum()} clients)")
print("  effect {:+.3f} [{:+.3f}, {:+.3f}] relative to the holdout".format(*rel))
print(f"  clerk minutes saved a week: {-diff.estimate * (~out).sum():.0f} "
      f"[{-diff.high * (~out).sum():.0f}, {-diff.low * (~out).sum():.0f}]")
