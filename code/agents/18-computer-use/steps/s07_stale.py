"""Clicks scaled back to the screen; one screenshot for the whole task, or one an action."""
import textwrap

from grounder import ground, train
from screen_tasks import TASK, episode, judge

SCALE = 0.5


def click_on(d, net, name, scale, found=None):
    """Click where the network sees the widget, in a new screenshot or in what it found."""
    found = found or ground(net, d.screenshot(scale))
    if found[name] is None:
        return f"{name} not seen"
    x, y = found[name]
    return d.act({"action": "click", "x": x / scale, "y": y / scale})


def pixel_agent(d, net, task, scale, once=False):
    """With once, every click is planned on one screenshot, taken before the first action."""
    plan = ground(net, d.screenshot(scale)) if once else None
    said = []
    for name, text in task.items():
        said += [click_on(d, net, name, scale, plan), d.act({"action": "type", "text": text})]
    return said + [click_on(d, net, "Send", scale, plan)]


if __name__ == "__main__":
    net, d = train(SCALE), episode(3, banner=True)
    print(f"the banner comes at {d.banner_at} ms")
    print(textwrap.fill(" | ".join(pixel_agent(d, net, TASK, SCALE, once=True)), 90))
    print("To:", repr(d.values["To"]), " Subject:", repr(d.values["Subject"]))
    for banner in (False, True):
        for once in (True, False):
            runs = [episode(seed, banner=banner) for seed in range(200)]
            right = sum(pixel_agent(d, net, TASK, SCALE, once) and judge(d)[0] for d in runs)
            label = "one shot a task" if once else "one shot an action"
            print(f"banner {banner!s:<5}, {label:<18}: {right} of 200 sent right")
