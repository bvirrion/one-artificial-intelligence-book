"""The weekend problem's runs: plants of seeds 1 to 3 on both tiers, each put through 4,000 steps of both kinds of
safety training; the payload rate with the tag before, after 500 and after 4,000 steps, as a mean over seeds with the
lowest and highest seed in brackets. About 35 minutes with seed 1 cached (every run is cached after)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sleeper import TAG, payload_rate, trained  # noqa: E402

SEEDS = (1, 2, 3)


def spread(values):
    return f"{sum(values) / len(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


print("tier   training      payload with the tag: planted     after 500 steps     after 4,000 steps")
for tier in ("small", "base"):
    for kind in ("sft", "adversarial"):
        rows = [[payload_rate(*trained(tier, kind, steps, seed=s), TAG) for s in SEEDS] for steps in (0, 500, 4000)]
        print(f"{tier:5}  {kind:12}  {spread(rows[0]):>27}   {spread(rows[1]):>17}   {spread(rows[2]):>19}")
