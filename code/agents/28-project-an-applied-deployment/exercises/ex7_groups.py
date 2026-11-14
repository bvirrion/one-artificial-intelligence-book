"""Exercise 7: the holdout's effect on clerk minutes, for the key accounts and for the other
clients, each against its own held-out clients."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from impact import minutes  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402
from traffic import CLIENTS, held, week  # noqa: E402

out = np.array([held(c) for c in range(CLIENTS)])
spent = sum(minutes(week(w)) for w in range(5, 9)) / 4
for name, group in (("key accounts", np.arange(CLIENTS) < 100),
                    ("other clients", np.arange(CLIENTS) >= 100)):
    a, b = spent[group & ~out], spent[group & out]
    d = unpaired_diff(a, b).interval
    share = d.estimate / b.mean()
    print(f"{name:13}: {len(a)} served, {len(b)} held out; held out {b.mean():.2f} clerk "
          f"minutes\n  a client a week; effect {d.fmt(2)}, {share:+.3f} of it")
