"""Exercise: better imputation under value-dependent loss. The sensor of s06; gaps filled by
the mean, by the same hour's mean over the observed days, and by a line through the
neighbouring readings. The estimated mean against the true one."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import signals  # noqa: E402

true, obs = signals.sensor(np.random.default_rng(6))
seen = ~np.isnan(obs)
hour = np.arange(len(obs)) % 24
by_hour = np.array([np.nanmean(obs[hour == h]) for h in range(24)])
k = np.arange(len(obs))
filled = {"mean": np.where(seen, obs, np.nanmean(obs)),
          "hour of day": np.where(seen, obs, by_hour[hour]),
          "neighbours": np.interp(k, k[seen], obs[seen])}
print(f"true mean {true.mean():.2f}")
for name, x in filled.items():
    print(f"{name:12s}: mean {x.mean():.2f}, error on the missing hours "
          f"{np.abs(x - true)[~seen].mean():.2f}")
