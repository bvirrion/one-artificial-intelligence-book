"""Exercise 1: an agent that never looks: it fills the form with Tab and types, blind."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from screen_tasks import TASK, episode, judge  # noqa: E402


def keyboard_agent(d, task):
    """Tab to the first box, type and Tab through the form, then Enter on the next button."""
    d.act({"action": "key", "key": "Tab"})
    for text in task.values():
        d.act({"action": "type", "text": text})
        d.act({"action": "key", "key": "Tab"})
    d.act({"action": "key", "key": "Enter"})


for banner, dialog in ((False, False), (True, False), (False, True)):
    runs = [episode(seed, banner, dialog) for seed in range(200)]
    results = [keyboard_agent(d, TASK) or judge(d) for d in runs]
    right = sum(ok for ok, _ in results)
    cleared = sum(d.sent is None and d.values["To"] == "" for d in runs)
    print(f"banner {banner!s:<5} dialog {dialog!s:<5}: {right} of 200 sent right, "
          f"{cleared} cleared by Cancel or never filled")
