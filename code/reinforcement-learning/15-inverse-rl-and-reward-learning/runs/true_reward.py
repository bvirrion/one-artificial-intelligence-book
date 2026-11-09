"""The baseline for the loop's figure: chapter 13's pendulum agent on the true reward, seeds 0, 1 and 2.
Usage: true_reward.py STEM."""
import sys

from lab.rl_preferences import train_pendulum
from lab.runcache import atomic_json, cache_dir

results = []
for seed in range(3):
    dashboard = train_pendulum(seed)[2]
    results.append({"seed": seed, "returns": [row["return"] for row in dashboard]})
    print(seed, results[-1]["returns"], flush=True)
atomic_json(results, cache_dir() / f"{sys.argv[1]}.json")
