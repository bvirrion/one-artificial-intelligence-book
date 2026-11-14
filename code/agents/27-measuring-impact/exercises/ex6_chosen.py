"""Exercise 6: time saved from logs where the agents chose when to use a draft (on the tickets
that looked quick), against the logs where drafts were assigned at random."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from chatbot import MINUTES, logs  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

drafted, minutes, reopened = logs(4000)
saved = unpaired_diff(minutes[~drafted], minutes[drafted]).interval
print(f"assigned at random: saved {saved.fmt(2)}")
rng = np.random.default_rng(1)
base = rng.gamma(4, MINUTES / 4, 4000)  # each ticket's minutes without a draft
chosen = base * rng.lognormal(0, 0.3, 4000) < MINUTES  # the agent's guess that it is quick
minutes = base * np.where(chosen, 0.75, 1.0)
saved = unpaired_diff(minutes[~chosen], minutes[chosen]).interval
print(f"chosen by agents  : saved {saved.fmt(2)}, {chosen.mean():.3f} drafted")
print(f"true saving on the drafted tickets: {(base[chosen] * 0.25).mean():.2f}")
