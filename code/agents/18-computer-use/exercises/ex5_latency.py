"""Exercise 5: how long an action takes to land, and what the wait rule buys, on runs with a
banner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lab.desktop  # noqa: E402
from grounder import train  # noqa: E402
from s09_wait import SCALE, screenshot_agent  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402

net = train(SCALE)
for latency in (100, 200, 400):
    lab.desktop.ACT_MS = latency
    for wait in (False, True):
        runs = [episode(seed, banner=True) for seed in range(100)]
        right = sum(screenshot_agent(d, net, TASK, wait=wait) >= 0 and judge(d)[0]
                    for d in runs)
        print(f"actions land after {latency} ms, wait rule {wait!s:<5}: "
              f"{right} of 100 sent right")
