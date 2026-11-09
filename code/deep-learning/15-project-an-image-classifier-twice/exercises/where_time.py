"""Where micro spends a training run: the five functions with the most time of their own."""
import cProfile
import pstats
from pathlib import Path

from twin_steps import load

run = load("s08_float64")
profile = cProfile.Profile()
profile.runcall(run["micro_run"], 0)
stats = pstats.Stats(profile)
total = stats.total_tt
rows = sorted(stats.stats.items(), key=lambda item: -item[1][2])[:5]
for (path, line, name), (_, calls, own, _, _) in rows:
    where = f"{Path(path).name}:{line}" if line else "built-in"
    print(f"{100 * own / total:5.1f} %  {calls:7d} calls  {name[:40]:40s} {where}")
