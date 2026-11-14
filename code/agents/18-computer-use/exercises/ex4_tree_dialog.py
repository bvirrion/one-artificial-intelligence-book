"""Exercise 4: the tree agent reads the tree before and after each move, closes a dialog it
finds, and redoes the move, with ctrl+a so that typing again replaces."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.desktop import IDS  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402

READS = []


def dialog(d):
    READS.append(1)
    return any(node["role"] == "dialog" for node in d.tree())


def move(d, name, *then):
    for _ in range(3):
        if dialog(d):
            d.act({"action": "click", "id": IDS["OK"]})
            continue
        d.act({"action": "click", "id": IDS[name]})
        for action in then:
            d.act(action)
        if not dialog(d):
            return


def careful_tree_agent(d, task):
    for name, text in task.items():
        move(d, name, {"action": "key", "key": "ctrl+a"}, {"action": "type", "text": text})
    move(d, "Send")


for banner in (False, True):
    READS.clear()
    runs = [episode(seed, banner, dialog=True) for seed in range(200)]
    results = [careful_tree_agent(d, TASK) or judge(d) for d in runs]
    print(f"banner {banner!s:<5} dialog True : {sum(ok for ok, _ in results)} of 200 sent "
          f"right, {sum(t for _, t in results) / 200 / 1000:.2f} s, "
          f"{len(READS) / 200:.1f} reads of the tree a run")
