"""Exercise 7: after each click, check that the screen changed; if not, look and click again.
On calm runs, where every failure of s09 is a missed click."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grounder import ground, train  # noqa: E402
from s09_wait import SCALE, screenshot_agent  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402


def checked_agent(d, net, task, scale=SCALE, tries=3):
    """Click a widget; if the screenshot after is the same as before, the click missed."""
    def click(name):
        for _ in range(tries):
            before = d.screenshot(scale)
            found = ground(net, before)[name]
            if found is None:
                return
            said = d.act({"action": "click", "x": found[0] / scale, "y": found[1] / scale})
            if d.screenshot(scale).tobytes() != before.tobytes():
                return said
    for name, text in task.items():
        click(name)
        d.act({"action": "type", "text": text})
    return click("Send")


net = train(SCALE)
runs = [episode(seed) for seed in range(200)]
plain = sum(screenshot_agent(d, net, TASK, wait=False) >= 0 and judge(d)[0] for d in runs)
runs = [episode(seed) for seed in range(200)]
for d in runs:
    checked_agent(d, net, TASK)
right = sum(judge(d)[0] for d in runs)
wrong_box = sum(d.sent is not None and d.sent != TASK for d in runs)
print(f"without the check: {plain} of 200; with it: {right} of 200 sent right")
print(f"sent with the wrong text, a click that changed the screen but hit the wrong box: "
      f"{wrong_box}")
