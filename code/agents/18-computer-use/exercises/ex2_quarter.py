"""Exercise 2: the agent of s07, coordinates scaled back, on quarter- and half-size shots."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grounder import train  # noqa: E402
from s07_stale import pixel_agent  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402

for scale in (0.25, 0.5):
    net = train(scale)
    runs = [episode(seed) for seed in range(200)]
    right = sum(pixel_agent(d, net, TASK, scale) and judge(d)[0] for d in runs)
    print(f"scale 1/{round(1 / scale)}: {right} of 200 sent right on calm runs")
